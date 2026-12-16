# SPDX-License-Identifier: Apache-2.0
"""The decode split-prep gate keeps the joint path outside its validated shapes."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_sail import envs

PATH = (
    Path(__file__).resolve().parents[2]
    / "vllm_sail/models/step5/ops/decode_split_prep.py"
)


def _load_gate(
    *,
    registered=True,
    env_on=True,
    ppu=True,
    cap89=True,
    cap80=False,
    main_supported=True,
):
    functions = [
        node
        for node in ast.parse(PATH.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("_split_supported", "_split_supported_sm80")
    ]
    for function in functions:
        function.body = [
            node for node in function.body if not isinstance(node, ast.ImportFrom)
        ]
    dtypes = {name: object() for name in ("bf16", "f32", "f16", "i64", "u8", "fp8")}
    vllm_ops = SimpleNamespace()
    if registered:
        vllm_ops.ppu_step5_qknorm_rope_cache = object()
    namespace = {
        "torch": SimpleNamespace(
            bfloat16=dtypes["bf16"],
            float32=dtypes["f32"],
            float16=dtypes["f16"],
            int64=dtypes["i64"],
            uint8=dtypes["u8"],
            float8_e4m3fn=dtypes["fp8"],
            ops=SimpleNamespace(vllm=vllm_ops),
        ),
        "envs": SimpleNamespace(VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV=env_on),
        "current_platform": SimpleNamespace(
            is_ppu=lambda: ppu,
            has_device_capability=lambda capability: cap89 and capability == 89,
            is_device_capability=lambda capability: cap80 and capability == 80,
        ),
        "_main_supported": lambda *args: main_supported,
    }
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), str(PATH), "exec"),
        namespace,
    )
    name = "_split_supported_sm80" if cap80 else "_split_supported"
    return namespace[name], dtypes


def _tensor(dtype, shape, stride=None, device="cuda:0"):
    if stride is None:
        stride = tuple(
            1 if i == len(shape) - 1 else shape[i + 1] for i in range(len(shape))
        )
    return SimpleNamespace(
        dtype=dtype,
        shape=shape,
        ndim=len(shape),
        stride=lambda dim=None: stride if dim is None else stride[dim],
        device=device,
        is_cuda=device.startswith("cuda"),
        is_contiguous=lambda: True,
        numel=lambda: shape[0] if shape else 1,
    )


def _args(
    dtypes,
    *,
    tokens=64,
    heads=4,
    rotary=32,
    cache_dtype=None,
    q_dtype=None,
    sm80=False,
    weights_dtype="f32",
):
    bf16, f32, i64 = dtypes["bf16"], dtypes["f32"], dtypes["i64"]
    cache_dtype = bf16 if cache_dtype is None else cache_dtype
    main_inputs = (
        _tensor(bf16, (tokens, 18 * 192)),
        _tensor(f32 if sm80 else bf16, (192,)),
        _tensor(f32 if sm80 else bf16, (192,)),
        _tensor(bf16, (4096, 64)),
        _tensor(i64, (tokens,)),
        _tensor(cache_dtype, (4, 64, 1, 192)),
        _tensor(cache_dtype, (4, 64, 1, 192)),
        16,
        1,
        64,
        1e-5 if sm80 else 1e-6,
        1.0,
        None,
        None,
    )
    ring = SimpleNamespace(
        rows=_tensor(bf16, (256, 512)),
        capacity=256,
        metadata=lambda: SimpleNamespace(base=_tensor(i64, (tokens,))),
    )
    cache = SimpleNamespace(mean=_tensor(dtypes["u8"], (1, 32, 256)))
    return (
        _tensor(bf16, (tokens, heads * 256)),
        _tensor(bf16, (tokens, 256)),
        _tensor(dtypes[weights_dtype], (tokens, heads)),
        _tensor(bf16, (256,)),
        _tensor(bf16, (256,)),
        _tensor(bf16, (256,)),
        _tensor(bf16, (4096, rotary)),
        _tensor(i64, (tokens,)),
        True,
        main_inputs,
        cache,
        ring,
        _tensor(bf16, (tokens, 256)),
        _tensor(i64, (tokens,)),
        q_dtype,
    )


def test_eligible_decode_shape_splits():
    gate, dtypes = _load_gate()
    assert gate(*_args(dtypes))


@pytest.mark.parametrize("sm80", [False, True])
@pytest.mark.parametrize(
    "weights_dtype, supported",
    [("f32", True), ("bf16", True), ("f16", False), ("fp8", False), ("i64", False)],
)
def test_split_weights_dtype_contract(sm80, weights_dtype, supported):
    gate, dtypes = _load_gate(cap80=sm80, cap89=not sm80)
    assert gate(*_args(dtypes, sm80=sm80, weights_dtype=weights_dtype)) is supported


@pytest.mark.parametrize(
    "overrides",
    [
        {"tokens": 0},
        {"tokens": 256},
        {"heads": 2},
        {"heads": 16},
        {"rotary": 128},
        {"cache_dtype": "fp8"},
        {"q_dtype": "fp8"},
    ],
)
def test_out_of_scope_shapes_keep_joint(overrides):
    gate, dtypes = _load_gate()
    if overrides.get("cache_dtype") == "fp8":
        overrides["cache_dtype"] = dtypes["fp8"]
    if overrides.get("q_dtype") == "fp8":
        overrides["q_dtype"] = dtypes["fp8"]
    assert not gate(*_args(dtypes, **overrides))


@pytest.mark.parametrize(
    "kwargs",
    [{"env_on": False}, {"ppu": False}, {"cap89": False}, {"registered": False}],
)
def test_disabled_environment_keeps_joint(kwargs):
    gate, dtypes = _load_gate(**kwargs)
    assert not gate(*_args(dtypes))


def test_incomplete_csa_inputs_keep_joint():
    gate, dtypes = _load_gate()
    args = list(_args(dtypes))
    args[12] = None  # decode_z missing while the summary cache is present
    assert not gate(*args)


@pytest.mark.parametrize("tokens", [1, 4, 32, 64, 128])
def test_sm80_tp4_split_gate(tokens):
    gate, dtypes = _load_gate(cap89=False, cap80=True, registered=False)
    assert gate(*_args(dtypes, tokens=tokens, sm80=True))


@pytest.mark.parametrize(
    "field",
    ["tokens", "heads", "rotary", "norm", "eps", "device", "cache_stride", "csa"],
)
def test_sm80_unvalidated_contract_keeps_joint(field):
    gate, dtypes = _load_gate(cap89=False, cap80=True)
    args = list(_args(dtypes, sm80=True))
    main = list(args[9])
    if field == "tokens":
        args = list(_args(dtypes, sm80=True, tokens=129))
    elif field == "heads":
        args[0] = _tensor(dtypes["bf16"], (64, 8 * 256))
    elif field == "rotary":
        args[6] = _tensor(dtypes["bf16"], (4096, 64))
    elif field == "norm":
        main[1] = _tensor(dtypes["bf16"], (192,))
    elif field == "eps":
        main[10] = 1e-6
    elif field == "device":
        args[1].device = "cuda:1"
    elif field == "cache_stride":
        main[6] = _tensor(dtypes["bf16"], (4, 64, 1, 192), (24576, 384, 192, 1))
    elif field == "csa":
        args[10].mean = _tensor(dtypes["fp8"], (1, 32, 256))
    if field != "tokens":
        args[9] = tuple(main)
    assert not gate(*args)


@pytest.mark.parametrize("options", [{"env_on": False}, {"main_supported": False}])
def test_sm80_disabled_or_main_rejected_keeps_joint(options):
    gate, dtypes = _load_gate(cap89=False, cap80=True, **options)
    assert not gate(*_args(dtypes, sm80=True))


def test_default_matches_library_contract():
    assert envs.VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV is True
    assert envs.VLLM_PPU_STEP5_QKNORM_ROPE_CACHEKV is True
