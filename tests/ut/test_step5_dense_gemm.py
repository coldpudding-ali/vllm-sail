# SPDX-License-Identifier: Apache-2.0
"""CPU construction and source contracts for Dense-only Step5 TP FFNs."""

import inspect
from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch
from vllm_sail import envs

MODEL = "vllm.models.step5.nvidia.model"
DENSE_PATCH = "vllm_sail/patch/performance/step5_dense_gemm.py"


@pytest.fixture(autouse=True)
def clean_flags(monkeypatch):
    for name in dir(envs):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def constructor(modules):
    calls = []
    platform = SimpleNamespace(ppu=True)
    platform.is_ppu = lambda: platform.ppu
    parallel = SimpleNamespace(size=4)
    modules("vllm.platforms", current_platform=platform)

    class MLP:
        def __init__(
            self,
            config,
            hidden_size,
            intermediate_size,
            hidden_act,
            quant_config=None,
            reduce_results=True,
            prefix="",
            sequence_parallel=False,
            can_shard_sequence_parallel=False,
            reduce_in_fp32=False,
        ):
            calls.append(dict(locals()))
            self.shard_sequence_parallel = False
            self.reduce_in_fp32 = reduce_in_fp32

    model = modules(
        MODEL,
        Step5MLP=MLP,
        get_tensor_model_parallel_world_size=lambda: parallel.size,
    )
    original = MLP.__init__
    return SimpleNamespace(
        model=model,
        original=original,
        calls=calls,
        platform=platform,
        parallel=parallel,
    )


def install_dense():
    patch = load_patch(DENSE_PATCH)
    patch.install()
    patch.install()


@pytest.mark.parametrize(
    "prefix", ["model.layers.0.mlp", "model.layers.88.mtp_block.mlp"]
)
@pytest.mark.parametrize("positional", [False, True])
def test_dense_constructs_tp_weights_before_enabling_sp(
    constructor, monkeypatch, prefix, positional
):
    h = constructor
    install_dense()
    monkeypatch.setenv("VLLM_SAIL_STEP5_TP_DENSE_FFN", "1")
    config, quant = object(), object()
    kwargs = dict(
        config=config,
        hidden_size=4096,
        intermediate_size=12288,
        hidden_act="silu",
        quant_config=quant,
        reduce_results=True,
        prefix=prefix,
        sequence_parallel=True,
        can_shard_sequence_parallel=True,
        reduce_in_fp32=False,
    )
    mlp = (
        h.model.Step5MLP(*kwargs.values()) if positional else h.model.Step5MLP(**kwargs)
    )
    call = h.calls[-1]
    assert call["config"] is config and call["quant_config"] is quant
    assert call["prefix"] == prefix and call["hidden_act"] == "silu"
    assert not call["sequence_parallel"] and not call["reduce_results"]
    assert mlp.shard_sequence_parallel
    assert mlp.reduce_in_fp32 is False


@pytest.mark.parametrize(
    "changes",
    [
        {"flag": "0"},
        {"ppu": False},
        {"sequence_parallel": False},
        {"can_shard_sequence_parallel": False},
        {"tp": 1},
        {"hidden_size": 4097},
        {"intermediate_size": 12289},
        {"prefix": "model.layers.0.moe.share_expert"},
        {"prefix": "model.layers.0.other"},
    ],
)
def test_dense_ineligible_constructor_delegates_unchanged(
    constructor, monkeypatch, changes
):
    h = constructor
    install_dense()
    changes = dict(changes)
    monkeypatch.setenv("VLLM_SAIL_STEP5_TP_DENSE_FFN", changes.pop("flag", "1"))
    h.platform.ppu = changes.pop("ppu", True)
    h.parallel.size = changes.pop("tp", 4)
    kwargs = dict(
        config=object(),
        hidden_size=4096,
        intermediate_size=12288,
        hidden_act="silu",
        prefix="model.layers.0.mlp",
        sequence_parallel=True,
        can_shard_sequence_parallel=True,
        reduce_results=True,
        reduce_in_fp32=True,
    )
    kwargs.update(changes)
    mlp = h.model.Step5MLP(**kwargs)
    assert all(h.calls[-1][key] is value for key, value in kwargs.items())
    assert not mlp.shard_sequence_parallel


def test_dense_installation_is_marked_idempotent_and_preserves_signature(constructor):
    h = constructor
    install_dense()
    installed = h.model.Step5MLP.__init__
    assert installed is not h.original
    assert installed.__vllm_sail_patch__[MODEL + ".Step5MLP.__init__"] is h.original
    assert inspect.signature(installed) == inspect.signature(h.original)


def test_dense_leaf_is_lazy_and_category_installs_it(constructor, modules):
    h = constructor
    dense = load_patch(DENSE_PATCH)
    assert h.model.Step5MLP.__init__ is h.original
    modules("vllm_sail.patch.performance.step5_dense_gemm", install=dense.install)
    for name in (
        "fla",
        "kimi_k3_attn_res",
        "kimi_k3_dsa_front_end",
        "mla_mqa_query_concat",
        "qsa_select_config",
        "sparse_mla_fp8_prefill",
        "step5_dsa",
        "step5_dsa_selector",
        "step5_dsa_prefill",
        "step5_fused_router",
        "step5_norm",
        "step5_qknorm_rope_cache",
        "step5_small_kernels",
        "step5_swa_decode",
        "topk_topp_sparse_histogram",
    ):
        modules("vllm_sail.patch.performance." + name, install=lambda: None)
    load_patch("vllm_sail/patch/performance/__init__.py")
    assert h.model.Step5MLP.__init__ is not h.original
    dense.install()


def test_dense_nonppu_install_does_not_touch_constructor(constructor):
    h = constructor
    h.platform.ppu = False
    install_dense()
    assert h.model.Step5MLP.__init__ is h.original
