# SPDX-License-Identifier: Apache-2.0
"""PPU dense dispatch and its upstream linear-constructor boundary.

Also covers the second entry point into the same BF16 DeepGEMM gate: Kimi-K3's
raw-weight ``low_latency_linear``, which never passes through a linear layer.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch
from tests.support.source import (
    PACKAGE_ROOT,
    assert_accepts_upstream_keywords,
    function,
)

DENSE_PATCH = "vllm_sail/patch/enhancement/dense.py"


@pytest.mark.parametrize("is_ppu", [False, True])
@pytest.mark.parametrize(
    "args,kwargs,expected_backend",
    [
        ((), {}, "auto"),
        (("auto",), {}, "auto"),
        (("torch",), {}, "torch"),
        ((), {"linear_backend": "flashinfer_cublas"}, "flashinfer_cublas"),
    ],
)
def test_dense_dispatch_accepts_and_preserves_linear_backend(
    is_ppu, args, kwargs, expected_backend
):
    ppu_gemm, upstream_gemm = object(), object()
    calls = []

    def original(linear_backend="auto"):
        calls.append(linear_backend)
        return upstream_gemm

    dispatch = function(
        "vllm_sail/patch/enhancement/dense.py",
        "dispatch_unquantized_gemm",
        {
            "current_platform": SimpleNamespace(is_ppu=lambda: is_ppu),
            "ppu_unquantized_gemm": ppu_gemm,
            "_original": original,
        },
    )

    assert dispatch(*args, **kwargs) is (ppu_gemm if is_ppu else upstream_gemm)
    assert calls == ([] if is_ppu else [expected_backend])


@pytest.mark.upstream_source
@pytest.mark.parametrize("linear_backend", [None, "auto", "torch"])
def test_upstream_unquantized_linear_init_accepts_ppu_dispatch(
    upstream_source_root, linear_backend
):
    """Run the real upstream constructor that compressed-tensors calls first."""
    ppu_gemm = object()
    namespace = {
        "current_platform": SimpleNamespace(is_ppu=lambda: True),
        "ppu_unquantized_gemm": ppu_gemm,
        "get_current_vllm_config_or_none": lambda: (
            None
            if linear_backend is None
            else SimpleNamespace(
                kernel_config=SimpleNamespace(linear_backend=linear_backend)
            )
        ),
    }
    function(
        "vllm_sail/patch/enhancement/dense.py",
        "dispatch_unquantized_gemm",
        namespace,
    )
    init = function(
        upstream_source_root / "vllm/model_executor/layers/linear.py",
        "UnquantizedLinearMethod.__init__",
        namespace,
    )
    method = SimpleNamespace()
    init(method)
    assert method._gemm_impl is ppu_gemm


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "local,local_name,upstream,upstream_name",
    [
        (
            "dense",
            "dispatch_unquantized_gemm",
            "model_executor/layers/utils",
            "dispatch_unquantized_gemm",
        ),
        (
            "dense",
            "low_latency_linear",
            "models/kimi_k3/nvidia/low_latency_gemm",
            "low_latency_linear",
        ),
    ],
)
def test_replacements_accept_upstream_keywords(
    upstream_source_root, local, local_name, upstream, upstream_name
):
    assert_accepts_upstream_keywords(
        local, local_name, upstream_source_root, upstream, upstream_name
    )


# ---------------------------------------------------------------------------
# low_latency_linear: the raw-weight entry into the BF16 DeepGEMM gate.
# ---------------------------------------------------------------------------
@pytest.fixture
def low_latency_linear(monkeypatch):
    """The real replacement body with the gate, the custom op and upstream doubled."""
    calls = []
    deepgemm_out = object()

    def fake_op(x, weight, bias):
        calls.append(("deepgemm", x, weight, bias))
        return deepgemm_out

    def upstream(x, weight):
        calls.append(("upstream", x, weight))
        return "upstream"

    # The body imports the gate lazily; a fake module keeps this test torch-free.
    gate = SimpleNamespace(should_use_deepgemm_for_bf16_linear=None)
    monkeypatch.setitem(sys.modules, "vllm_sail.utils.deep_gemm", gate)
    torch = SimpleNamespace(
        ops=SimpleNamespace(vllm=SimpleNamespace(ppu_bf16_deepgemm_linear=fake_op))
    )
    fn = function(
        DENSE_PATCH,
        "low_latency_linear",
        {"torch": torch, "_original_low_latency_linear": upstream},
    )
    return fn, gate, calls, deepgemm_out


@pytest.mark.parametrize("eligible", [True, False])
def test_low_latency_linear_consults_the_bf16_dense_gate(low_latency_linear, eligible):
    """Only the gate decides; the custom op is called with no bias.

    ``should_use_deepgemm_for_bf16_linear`` already encodes the
    ``VLLM_SAIL_DENSE_BF16_DEEPGEMM`` switch, BF16/contiguity and the N rules,
    so the raw-weight path admits and rejects exactly what the layer path does.
    """
    fn, gate, calls, deepgemm_out = low_latency_linear
    x, weight = object(), object()
    seen = []

    def should_use(a, b, bias=None):
        seen.append((a, b, bias))
        return eligible

    gate.should_use_deepgemm_for_bf16_linear = should_use

    assert fn(x, weight) is (deepgemm_out if eligible else "upstream")
    assert seen == [(x, weight, None)]
    assert calls == (
        [("deepgemm", x, weight, None)] if eligible else [("upstream", x, weight)]
    )


@pytest.mark.upstream_source
def test_low_latency_consumers_list_every_by_name_importer(upstream_source_root):
    """`from ... import low_latency_linear` binds the name at import time.

    A by-name importer missing from ``_LOW_LATENCY_CONSUMERS`` keeps the original
    (acblas) function when it was imported before the patch module, so the list
    must track upstream's importers exactly.
    """
    provider = "vllm.models.kimi_k3.nvidia.low_latency_gemm"
    tree = ast.parse((PACKAGE_ROOT / DENSE_PATCH).read_text())
    consumers = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_LOW_LATENCY_CONSUMERS"
            for target in node.targets
        )
    )
    importers = set()
    for path in sorted((upstream_source_root / "vllm").rglob("*.py")):
        text = path.read_text()
        if provider not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if (
                isinstance(node, ast.ImportFrom)
                and not node.level
                and node.module == provider
                and any(
                    alias.name == "low_latency_linear" and not alias.asname
                    for alias in node.names
                )
            ):
                parts = path.relative_to(upstream_source_root).with_suffix("").parts
                importers.add(
                    ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
                )
    assert set(consumers) == importers


@pytest.fixture
def step5_dense(monkeypatch):
    import importlib
    from functools import wraps
    from types import MethodType, ModuleType

    from vllm_sail.patch.utils import PATCH_MARKER, patch

    model = ModuleType("vllm.models.step5.nvidia.model")
    mtp = ModuleType("vllm.models.step5.nvidia.mtp")

    class QKV:
        def forward(self, hidden_states):
            return "old-qkv"

    class Index:
        def forward(self, input_):
            return "old-index"

    class Linear:
        def __init__(self):
            self.weight = object()
            self.bias = None

        def forward(self, input):
            return "old-linear"

    class MTP:
        def __init__(self, vllm_config, prefix):
            self.eh_proj = Linear()
            self.saved_weight = self.eh_proj.weight
            self.config = vllm_config
            self.prefix = prefix

    model.Step5FusedQKVIndexerLinear = QKV
    model.Step5SparseIndexerIndexTPLinear = Index
    mtp.Step5MultiTokenPredictorLayer = MTP
    monkeypatch.setitem(__import__("sys").modules, model.__name__, model)
    monkeypatch.setitem(__import__("sys").modules, mtp.__name__, mtp)
    monkeypatch.setattr("vllm_sail.patch.utils.PATCH_REGISTRY", [])
    calls = []
    output = SimpleNamespace()

    class Matrix:
        def __getitem__(self, key):
            assert key[0] is Ellipsis
            return key[1].start, key[1].stop

    output.matrix = Matrix()

    def gemm(layer, x, weight, bias=None):
        calls.append((layer, x, weight, bias))
        return output.matrix

    namespace = dict(
        importlib=importlib,
        MethodType=MethodType,
        wraps=wraps,
        patch=patch,
        PATCH_MARKER=PATCH_MARKER,
        current_platform=SimpleNamespace(is_ppu=lambda: True),
        ppu_unquantized_gemm=gemm,
        _STEP5_META=dict(
            reason="Step5 BF16 dispatch",
            remove_when="Step5 uses unquantized GEMM dispatch",
        ),
    )
    for name in (
        "_step5_qkv_forward",
        "_step5_index_forward",
        "_step5_eh_forward",
        "_step5_mtp_init",
        "install_step5_dense",
    ):
        function("vllm_sail/patch/enhancement/dense.py", name, namespace)
    return SimpleNamespace(
        model=model,
        mtp=mtp,
        namespace=namespace,
        calls=calls,
        output=output,
        Linear=Linear,
    )


def test_step5_special_forwards_reach_dense_dispatch_preserving_results(step5_dense):
    from vllm_sail.patch.utils import PATCH_MARKER, PATCH_REGISTRY

    p = step5_dense
    original = p.model.Step5FusedQKVIndexerLinear.forward
    p.namespace["install_step5_dense"]()
    replacement = p.model.Step5FusedQKVIndexerLinear.forward
    assert (
        getattr(replacement, PATCH_MARKER)[
            p.model.__name__ + ".Step5FusedQKVIndexerLinear.forward"
        ]
        is original
    )
    count = len(PATCH_REGISTRY)
    p.namespace["install_step5_dense"]()
    assert p.model.Step5FusedQKVIndexerLinear.forward is replacement
    assert len(PATCH_REGISTRY) == count
    q = p.model.Step5FusedQKVIndexerLinear()
    q.weight, q.qkv_size = object(), 10
    x = object()
    assert q.forward(hidden_states=x) == ((None, 10), (10, None))
    i = p.model.Step5SparseIndexerIndexTPLinear()
    i.weight = object()
    assert i.forward(input_=x) == (p.output.matrix, None)
    assert p.calls == [(q, x, q.weight, None), (i, x, i.weight, None)]


def test_step5_mtp_binding_is_local_and_preserves_original_parameters(step5_dense):
    p = step5_dense
    p.namespace["install_step5_dense"]()
    config = object()
    m = p.mtp.Step5MultiTokenPredictorLayer(vllm_config=config, prefix="draft.92")
    assert m.config is config and m.prefix == "draft.92"
    assert m.eh_proj.weight is m.saved_weight
    x = object()
    assert m.eh_proj.forward(input=x) is p.output.matrix
    assert p.calls[-1] == (m.eh_proj, x, m.saved_weight, None)
    assert p.Linear().forward(x) == "old-linear"


def test_step5_non_ppu_mtp_instance_keeps_original_forward(step5_dense):
    p = step5_dense
    p.namespace["current_platform"].is_ppu = lambda: False
    p.namespace["install_step5_dense"]()
    m = p.mtp.Step5MultiTokenPredictorLayer(None, "")
    assert m.eh_proj.forward(None) == "old-linear"
    assert not p.calls


def test_step5_missing_module_or_class_is_optional_but_dependency_errors_raise(
    step5_dense, monkeypatch
):
    p = step5_dense
    real_import = p.namespace["importlib"].import_module

    def missing(name):
        if name == p.model.__name__:
            raise ModuleNotFoundError("missing", name="vllm.models.step5")
        return real_import(name)

    monkeypatch.setattr(p.namespace["importlib"], "import_module", missing)
    del p.mtp.Step5MultiTokenPredictorLayer
    p.namespace["install_step5_dense"]()
    assert p.model.Step5FusedQKVIndexerLinear().forward(None) == "old-qkv"

    def dependency(name):
        raise ModuleNotFoundError("broken dependency", name="required_dependency")

    monkeypatch.setattr(p.namespace["importlib"], "import_module", dependency)
    with pytest.raises(ModuleNotFoundError, match="broken dependency"):
        p.namespace["install_step5_dense"]()


def vocab_embedding_init(original, is_ppu, capability=(8, 9)):
    return function(
        DENSE_PATCH,
        "vocab_parallel_embedding_init",
        {
            "_original_vocab_embedding_init": original,
            "current_platform": SimpleNamespace(
                is_ppu=lambda: is_ppu,
                is_device_capability=lambda value: value == capability,
            ),
        },
    )


@pytest.mark.parametrize("is_ppu", [False, True])
@pytest.mark.parametrize("variant", ["positional", "mixed", "keywords", "defaults"])
def test_vocab_embedding_init_forwards_arguments_once(is_ppu, variant):
    dtype, quant_config, quant_method, parallel_group = (object() for _ in range(4))
    args = (128, 16, dtype, 96, 64, quant_config, "model.embed_tokens")
    kwargs = dict(
        disable_tp=False,
        reduce_results=True,
        quant_method=quant_method,
        parallel_group=parallel_group,
    )
    if variant == "mixed":
        kwargs.update(params_dtype=dtype, quant_config=quant_config, prefix="embed")
        args = args[:2]
    elif variant == "keywords":
        kwargs.update(
            num_embeddings=128,
            embedding_dim=16,
            params_dtype=dtype,
            org_num_embeddings=96,
            padding_size=64,
            quant_config=quant_config,
            prefix="embed",
            disable_tp=True,
            reduce_results=False,
        )
        args = ()
    elif variant == "defaults":
        args = args[:2]
        kwargs = dict(
            disable_tp=False,
            reduce_results=False,
            parallel_group=None,
            quant_method=None,
        )
    calls = []
    layer = SimpleNamespace()
    weight = object()

    def original(owner, *received_args, **received_kwargs):
        calls.append((owner, received_args, received_kwargs))
        owner.use_fused_embedding = True
        owner.weight = weight
        owner.__dict__.update(received_kwargs)

    assert vocab_embedding_init(original, is_ppu)(layer, *args, **kwargs) is None
    assert calls == [(layer, args, kwargs)]
    assert all(
        actual is expected for actual, expected in zip(calls[0][1], args, strict=True)
    )
    assert all(calls[0][2][key] is value for key, value in kwargs.items())
    assert layer.__dict__ == dict(kwargs, weight=weight, use_fused_embedding=not is_ppu)


@pytest.mark.parametrize(
    "is_ppu,capability,disable_fusion",
    [
        (False, (8, 9), False),
        (True, (8, 0), False),
        (True, (8, 9), True),
        (True, (9, 0), False),
    ],
)
@pytest.mark.parametrize("upstream_fused", [False, True])
def test_vocab_embedding_init_overrides_only_m890_after_original(
    is_ppu, capability, disable_fusion, upstream_fused
):
    events = []
    layer = SimpleNamespace(use_fused_embedding=not upstream_fused)

    def original(owner):
        events.append("original")
        owner.use_fused_embedding = upstream_fused

    init = vocab_embedding_init(original, is_ppu, capability)

    def platform_check():
        events.append("platform")
        assert layer.use_fused_embedding is upstream_fused
        return is_ppu

    init.__globals__["current_platform"].is_ppu = platform_check
    assert init(layer) is None
    assert events == (["original", "platform"] if upstream_fused else ["original"])
    assert layer.use_fused_embedding is (upstream_fused and not disable_fusion)


@pytest.mark.parametrize("has_fused_attribute", [False, True])
def test_vocab_embedding_init_propagates_failure_without_attribute_changes(
    has_fused_attribute,
):
    class UntouchedLayer(SimpleNamespace):
        def __getattribute__(self, name):
            if name in ("weight", "use_fused_embedding"):
                pytest.fail(f"wrapper read {name} before initialization succeeded")
            return super().__getattribute__(name)

        def __setattr__(self, name, value):
            pytest.fail(f"wrapper wrote {name} after initialization failed")

    layer = UntouchedLayer()
    layer.__dict__["weight"] = object()
    if has_fused_attribute:
        layer.__dict__["use_fused_embedding"] = True
    before = layer.__dict__.copy()
    error = RuntimeError("upstream weight initialization failed")
    calls = []
    args, kwargs = (object(),), {"quant_method": object()}

    def original(owner, *received_args, **received_kwargs):
        calls.append((owner, received_args, received_kwargs))
        raise error

    init = vocab_embedding_init(original, True)
    init.__globals__["current_platform"].is_ppu = lambda: pytest.fail(
        "platform must not be consulted after original initialization fails"
    )
    with pytest.raises(RuntimeError) as raised:
        init(layer, *args, **kwargs)
    assert raised.value is error
    assert calls == [(layer, args, kwargs)]
    assert layer.__dict__ == before


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (9, 0)])
def test_vocab_embedding_init_lifecycle_and_wraps(
    modules, patch_utils_module, capability
):
    """Verify the installed constructor and its platform guard."""

    class VocabParallelEmbedding:
        def __init__(self):
            """Original constructor metadata."""
            self.use_fused_embedding = True

        forward, weight_loader, quant_method, weight = (object() for _ in range(4))

    preserved = VocabParallelEmbedding.__dict__.copy()
    original = VocabParallelEmbedding.__init__
    modules("torch")
    modules("vllm.logger", init_logger=lambda name: SimpleNamespace())
    modules("vllm.model_executor.layers.utils", dispatch_unquantized_gemm=lambda: None)
    provider = modules(
        "vllm.model_executor.layers.vocab_parallel_embedding",
        VocabParallelEmbedding=VocabParallelEmbedding,
    )
    modules(
        "vllm.models.kimi_k3.nvidia.low_latency_gemm", low_latency_linear=lambda: None
    )
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: True, is_device_capability=lambda value: value == capability
        ),
    )
    modules("vllm.utils.torch_utils", direct_register_custom_op=lambda **kwargs: None)
    dense = load_patch(DENSE_PATCH)
    replacement = dense.vocab_parallel_embedding_init
    assert dense._original_vocab_embedding_init is original
    assert VocabParallelEmbedding.__init__ is replacement
    assert replacement.__wrapped__ is original
    for attribute in ("__name__", "__qualname__", "__doc__", "__annotations__"):
        assert getattr(replacement, attribute) == getattr(original, attribute)
    for attribute, value in preserved.items():
        if attribute != "__init__":
            assert VocabParallelEmbedding.__dict__[attribute] is value
    assert VocabParallelEmbedding().use_fused_embedding is (capability != (8, 9))
    target = f"{provider.__name__}.VocabParallelEmbedding.__init__"
    (record,) = [r for r in patch_utils_module.PATCH_REGISTRY if r.target == target]
    assert record.kind == "class" and not record.was_missing
    assert patch_utils_module.original_of(replacement, record.target) is original
    assert all(
        term in record.reason.lower() for term in ("ppu", "cuda", "m890", "hggc")
    )
    assert "invalid argument" in record.reason.lower()
    assert all(
        term in record.remove_when.lower() for term in ("ppu", "embedding", "validat")
    )


@pytest.fixture
def upstream_vocab_embedding(upstream_source_root):
    """Real constructor and shard math; only weight creation is a device double."""
    path = (
        upstream_source_root / "vllm/model_executor/layers/vocab_parallel_embedding.py"
    )
    weight = object()
    created = []

    class Parent:
        def parameters(self):
            return ()

    class EmbeddingMethod:
        def create_weights(self, layer, *args, **kwargs):
            created.append((layer, args, kwargs))
            layer.weight = weight

    class UnquantizedEmbeddingMethod(EmbeddingMethod):
        pass

    namespace = {
        "PluggableLayer": Parent,
        "ParallelLMHead": type("ParallelLMHead", (), {}),
        "UnquantizedEmbeddingMethod": UnquantizedEmbeddingMethod,
        "DEFAULT_VOCAB_PADDING_SIZE": 64,
        "divide": lambda n, d: n // d,
        "get_tensor_model_parallel_rank": lambda: 0,
        "get_tensor_model_parallel_world_size": lambda: 2,
        "method_has_implemented_embedding": lambda method: True,
        "current_platform": SimpleNamespace(is_cpu=lambda: False, is_cuda=lambda: True),
        "torch": SimpleNamespace(get_default_dtype=lambda: "bf16"),
    }
    namespace["VocabParallelEmbeddingShardIndices"] = dataclass(slots=True)(
        function(path, "VocabParallelEmbeddingShardIndices", namespace)
    )
    for name in (
        "pad_vocab_size",
        "vocab_range_from_per_partition_vocab_size",
        "vocab_range_from_global_vocab_size",
    ):
        function(path, name, namespace)
    cls = function(path, "VocabParallelEmbedding", namespace)
    return cls, namespace, EmbeddingMethod, created, weight


@pytest.mark.upstream_source
@pytest.mark.parametrize("is_ppu", [False, True])
@pytest.mark.parametrize("disable_tp", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
def test_upstream_vocab_embedding_constructor_selection(
    upstream_vocab_embedding, is_ppu, disable_tp, quantized
):
    cls, namespace, quantized_method, created, weight = upstream_vocab_embedding
    method = (
        quantized_method() if quantized else namespace["UnquantizedEmbeddingMethod"]()
    )
    layer = cls.__new__(cls)
    original = cls.__init__
    observed = []

    def initialize(owner, *args, **kwargs):
        result = original(owner, *args, **kwargs)
        observed.append(owner.use_fused_embedding)
        return result

    assert (
        vocab_embedding_init(initialize, is_ppu)(
            layer, 128, 16, disable_tp=disable_tp, quant_method=method
        )
        is None
    )
    upstream_fused = not disable_tp and not quantized
    assert observed == [upstream_fused]
    assert layer.use_fused_embedding is (upstream_fused and not is_ppu)
    assert layer.tp_size == (1 if disable_tp else 2)
    assert layer.quant_method is method and layer.weight is weight
    assert len(created) == 1 and created[0][0] is layer
    assert created[0][1] == (16, [128 // layer.tp_size], 16, 128)
    assert created[0][2]["weight_loader"] == layer.weight_loader


@pytest.mark.upstream_source
@pytest.mark.parametrize("disable_tp", [False, True])
@pytest.mark.parametrize("reduce_results", [False, True])
@pytest.mark.parametrize("custom_group", [False, True])
def test_upstream_vocab_embedding_keeps_mask_gather_and_reduction(
    upstream_vocab_embedding, disable_tp, reduce_results, custom_group
):
    """Recording doubles prove upstream orchestration, not device/TP numerics."""
    cls, namespace, _, _, _ = upstream_vocab_embedding
    events = []
    ids, dtype, expanded_mask = object(), object(), object()
    output = SimpleNamespace(dtype=dtype)
    output.masked_fill_ = lambda mask, value: events.append(("zero", mask, value))
    output.view = lambda value: events.append(("view", value)) or output
    masked_input = SimpleNamespace(long=lambda: ids)
    input_mask = SimpleNamespace(
        unsqueeze=lambda dim: expanded_mask if dim == -1 else None
    )
    input_ = SimpleNamespace(long=lambda: ids)

    def mask(raw_input, *bounds):
        events.append(("mask", raw_input, bounds))
        return masked_input, input_mask

    def embedding(owner, indices):
        events.append(("gather", owner, indices))
        return output

    def reduce_global(value):
        events.append(("global_reduce", value))
        return value

    def reduce_group(value):
        events.append(("group_reduce", value))
        return value

    namespace.update(
        get_masked_input_and_mask=mask,
        tensor_model_parallel_all_reduce=reduce_global,
        is_fp8=lambda value: False,
        ops=SimpleNamespace(
            vocab_parallel_embedding=lambda *args: pytest.fail("native fusion on PPU")
        ),
    )
    group = (
        SimpleNamespace(rank_in_group=0, world_size=2, all_reduce=reduce_group)
        if custom_group
        else None
    )
    layer = cls.__new__(cls)
    vocab_embedding_init(cls.__init__, True)(
        layer,
        144,
        16,
        org_num_embeddings=96,
        disable_tp=disable_tp,
        reduce_results=reduce_results,
        parallel_group=group,
    )
    layer.quant_method.embedding = embedding
    assert layer.forward(input_) is output
    if disable_tp:
        assert events == [("gather", layer, ids)]
    else:
        shard = layer.shard_indices
        expected = [
            (
                "mask",
                input_,
                (
                    shard.org_vocab_start_index,
                    shard.org_vocab_end_index,
                    shard.num_org_vocab_padding,
                    shard.added_vocab_start_index,
                    shard.added_vocab_end_index,
                ),
            ),
            ("gather", layer, ids),
            ("zero", expanded_mask, 0),
        ]
        if reduce_results:
            expected.append(
                ("group_reduce" if custom_group else "global_reduce", output)
            )
        assert events == expected + [("view", dtype)]
