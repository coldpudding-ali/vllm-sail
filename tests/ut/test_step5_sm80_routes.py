# SPDX-License-Identifier: Apache-2.0
"""CPU tests for SM80 installation routing, without torch, vLLM or Triton."""

import ast
import functools
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
QK_PATCH = ROOT / "vllm_sail/patch/performance/step5_qknorm_rope_cache.py"
QK_OPS = ROOT / "vllm_sail/models/step5/ops/qknorm_rope_cache.py"
ROUTER_PATCH = ROOT / "vllm_sail/patch/performance/step5_fused_router.py"


def _load(path, name, namespace):
    tree = ast.parse(path.read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    node.decorator_list = []
    node.body = [n for n in node.body if not isinstance(n, ast.ImportFrom)]
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
    )
    return namespace[name]


def _platform(capability, ppu=True):
    return SimpleNamespace(
        is_ppu=lambda: ppu, is_device_capability=lambda value: capability == value
    )


@pytest.mark.parametrize("capability,ppu", [(80, True), (89, True), (80, False)])
@pytest.mark.parametrize("storage", ["byte", "fp16"])
def test_paged_sm80_baseline_accepts_both_storage_without_changing_sm89(
    monkeypatch, capability, ppu, storage
):
    import sys

    calls = []

    def software(*args, **kwargs):
        calls.append(("software", args, kwargs))
        return "scores"

    def upstream(*args, **kwargs):
        calls.append(("upstream", args, kwargs))
        return "scores"

    monkeypatch.setitem(
        sys.modules,
        "vllm_sail.models.step5.ops.soft_fp8",
        SimpleNamespace(paged_mqa_logits_sm90=software),
    )
    route = _load(
        ROOT / "vllm_sail/patch/performance/step5_dsa.py",
        "_paged_baseline",
        {"current_platform": _platform(capability, ppu)},
    )
    args, kwargs = (storage, object(), object()), {"schedule_meta": object()}
    assert route(upstream, *args, **kwargs) == "scores"
    assert calls == [
        ("software" if capability == 80 and ppu else "upstream", args, kwargs)
    ]


@pytest.mark.parametrize("capability,ppu", [(89, True), (90, True), (80, False)])
def test_qk_sm89_keeps_the_same_callable(capability, ppu):
    select = _load(
        QK_PATCH,
        "_select_cache_route",
        {
            "current_platform": _platform(capability, ppu),
        },
    )
    original_route = object()
    assert select(original_route) is original_route


def _sm80_qk_route(calls, *, enabled=True, supported=True):
    def original(*args, **kwargs):
        calls.append(("original", args, kwargs))
        return "fallback"

    def prepare(*args):
        calls.append(("sm80", args))
        return "q", "k"

    select = _load(
        QK_PATCH,
        "_select_cache_route",
        {
            "current_platform": _platform(80),
            "functools": functools,
            "_original": original,
            "_supported": lambda *args: supported,
            "envs": SimpleNamespace(VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV=enabled),
            "torch": SimpleNamespace(
                bfloat16="bf16",
                ops=SimpleNamespace(
                    vllm=SimpleNamespace(ppu_step5_qknorm_rope_cache=prepare)
                ),
            ),
        },
    )
    return select(object())


class QKV:
    shape = (64, 1)

    def __getitem__(self, key):
        return key


@pytest.mark.parametrize(
    "rows,heads,enabled,supported,fast",
    [
        (1, (16, 1), True, True, True),
        (11264, (8, 2), True, True, True),
        (11265, (8, 2), True, True, False),
        (65536, (16, 1), True, True, False),
        (0, (16, 1), True, True, False),
        (64, (4, 1), True, True, False),
        (64, (16, 2), False, True, False),
        (64, (16, 2), True, False, False),
    ],
)
def test_qk_sm80_reuses_switch_and_bounds(rows, heads, enabled, supported, fast):
    calls = []
    route = _sm80_qk_route(calls, enabled=enabled, supported=supported)
    QKV.shape = (rows, 1)
    args = (QKV(), *([None] * 7), *heads, 192, 64, 1e-6, 1.0)
    kwargs = {
        "q_dtype": None,
        "kv_cache_dtype": "auto",
        "q_scale": 1.0,
        "k_scale": "ks",
        "v_scale": "vs",
    }
    result = route(*args, **kwargs)
    assert calls[0][0] == ("sm80" if fast else "original")
    if fast:
        assert result[:2] == ("q", "k")
        assert result[2] == (slice(None), slice((heads[0] + heads[1]) * 192, None))
    else:
        assert result == "fallback"
        assert calls == [("original", args, kwargs)]


@pytest.mark.parametrize(
    "q_dtype,q_scale,fast",
    [
        (None, 1.0, True),
        ("bf16", 1.0, True),
        ("fp8", 1.0, False),
        (None, 0.5, False),
    ],
)
def test_qk_sm80_accepts_quantized_q_keywords(q_dtype, q_scale, fast):
    # Step5 always passes these keywords; quantized Q needs upstream's scaling.
    calls = []
    route = _sm80_qk_route(calls)
    qkv = QKV()
    args = (qkv, *([None] * 7), 16, 1, 192, 64, 1e-6, 1.0)
    kwargs = {
        "q_dtype": q_dtype,
        "kv_cache_dtype": "auto",
        "q_scale": q_scale,
        "k_scale": None,
        "v_scale": None,
    }
    result = route(*args, **kwargs)
    if fast:
        assert result[:2] == ("q", "k")
    else:
        assert result == "fallback"
        assert calls == [("original", args, kwargs)]


@pytest.mark.parametrize("capability,expected", [(80, "sm80"), (89, "sm89")])
def test_qk_registration_selects_once_and_keeps_mutations(capability, expected):
    records = []
    namespace = {
        "_registered": False,
        "current_platform": _platform(capability),
        "_fused_prepare": "sm89",
        "_fused_prepare_sm80": "sm80",
        "_fused_prepare_fake": "fake",
        "direct_register_custom_op": lambda **kwargs: records.append(kwargs),
    }
    register = _load(QK_OPS, "register_ops", namespace)
    register()
    register()
    assert len(records) == 1
    assert records[0]["op_func"] == expected
    assert records[0]["mutates_args"] == ["key_cache", "value_cache"]
    assert records[0]["op_name"] == "ppu_step5_qknorm_rope_cache"


@pytest.mark.parametrize("enabled", [False, True])
def test_sm80_router_never_installs_megamoe(enabled):
    calls = []
    namespace = {
        "_installed": False,
        "current_platform": _platform(80),
        "envs": SimpleNamespace(VLLM_SAIL_STEP5_FUSED_ROUTER=enabled),
        "_install_independent_topk_sm80": lambda: calls.append("sm80"),
    }
    install = _load(ROUTER_PATCH, "install", namespace)
    install()
    install()
    assert calls == (["sm80"] if enabled else [])
    assert namespace["_installed"]


def test_sm89_disabled_router_does_not_install_independent_topk():
    calls = []
    namespace = {
        "_installed": False,
        "current_platform": _platform(89),
        "envs": SimpleNamespace(
            VLLM_SAIL_STEP5_FUSED_ROUTER=False,
            VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP=False,
            VLLM_SAIL_MEGA_MOE_ULTRA_EP=False,
        ),
        "_install_independent_topk": lambda: calls.append("topk"),
    }
    install = _load(ROUTER_PATCH, "install", namespace)
    install()
    install()
    assert namespace["_installed"] and calls == []


def test_sm89_installed_topk_delegates_after_switch_is_disabled():
    node = next(
        n
        for n in ast.walk(ast.parse(ROUTER_PATCH.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "topk_sigmoid"
    )
    node.decorator_list = []
    calls = []
    namespace = {
        "envs": SimpleNamespace(VLLM_SAIL_STEP5_FUSED_ROUTER=False),
        "original": lambda *args: calls.append(args) or "native",
    }
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(ROUTER_PATCH), "exec"),
        namespace,
    )
    inputs = (object(), object(), object(), SimpleNamespace(shape=(1, 352)))
    assert namespace["topk_sigmoid"](*inputs, True, "bias", 2.0) == "native"
    assert calls == [(*inputs, True, "bias", 2.0)]


@pytest.mark.parametrize("capability", [80, 89])
def test_qk_enabled_after_disabled_start_keeps_upstream_when_op_is_missing(capability):
    calls = []
    namespace = {
        "current_platform": _platform(capability),
        "functools": functools,
        "_original": lambda *args, **kwargs: calls.append((args, kwargs)) or "native",
        "envs": SimpleNamespace(VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV=True),
        "torch": SimpleNamespace(ops=SimpleNamespace(vllm=SimpleNamespace())),
    }
    if capability == 80:
        route = _load(QK_PATCH, "_select_cache_route", namespace)(object())
    else:
        route = _load(QK_PATCH, "fused_qknorm_rope_cache", namespace)
    args = (QKV(), *([None] * 7), 16, 1, 192, 64, 1e-6, 1.0)
    assert route(*args) == "native"
    assert calls[0][0] == args


@pytest.mark.parametrize("rows", [65535, 65536])
@pytest.mark.parametrize("paired", [False, True])
def test_sm89_qk_large_token_grid_keeps_second_axis_bounded(rows, paired):
    records = []

    class Tensor:
        shape = (rows, 3456)

        def new_empty(self, shape):
            return shape

        def stride(self, dim=None):
            return (3456, 192, 1) if dim is None else 3456

        def numel(self):
            return rows

        def __getitem__(self, key):
            return key

    class Kernel:
        def __getitem__(self, grid):
            return lambda *a, **kw: records.append((grid, kw))

    namespace = {
        "torch": SimpleNamespace(Tensor=Tensor),
        "triton": SimpleNamespace(cdiv=lambda x, y: (x + y - 1) // y),
        "_qknorm_rope_cache_kernel": Kernel(),
        "_sliding_paired": Kernel(),
    }
    tensors = [Tensor() for _ in range(8)]
    if paired:
        path = ROOT / "vllm_sail/models/step5/ops/sliding_qknorm_rope_cache.py"
        launch = _load(path, "sliding_paired", namespace)
        launch(*tensors, 16, 1, 192, 192, 1e-6, 1.0, tile=1)
    else:
        launch = _load(QK_OPS, "_fused_prepare", namespace)
        launch(*tensors, 16, 1, 64, 1e-6, 1.0)
    grid, kwargs = records[0]
    assert grid == ((rows, 18) if rows > 65535 else (18, rows))
    assert kwargs["TOKEN_FIRST"] == (rows > 65535)
    assert grid[1] <= 65535


@pytest.mark.parametrize(
    "rows,rotary,expected",
    [
        (1, 64, (1, 1)),
        (32, 192, (1, 1)),
        (33, 64, (4, 4)),
        (128, 192, (4, 4)),
        (129, 64, (4, 1)),
        (129, 192, (8, 4)),
        (11264, 192, (8, 4)),
    ],
)
def test_sm80_qk_tiles_keep_second_grid_bounded(rows, rotary, expected):
    config = _load(QK_OPS, "_sm80_launch_config", {})
    assert config(rows, rotary) == expected
    assert (rows + expected[0] - 1) // expected[0] <= 65535


@pytest.mark.parametrize(
    "rows,warps", [(1, 8), (64, 8), (65, 4), (384, 4), (385, 1), (512, 1)]
)
def test_sm80_router_uses_its_measured_buckets(rows, warps):
    config = _load(ROUTER_PATCH, "_sm80_topk_warps", {})
    assert config(rows) == warps


def _indexer_fixture(monkeypatch, *, tokens=2048, heads=4, capability=80, enabled=True):
    import math
    import sys

    class Tensor:
        def __init__(self, shape, dtype="bf16"):
            self.shape, self.dtype = shape, dtype
            self.ndim, self.is_cuda, self.device = len(shape), True, "ppu:0"
            self.contiguous = True
            self.strides = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))

        def stride(self, dim):
            return self.strides[dim]

        def numel(self):
            return math.prod(self.shape)

        def is_contiguous(self):
            return self.contiguous

        def view(self, dtype):
            result = Tensor(self.shape, dtype)
            result.contiguous, result.strides = self.contiguous, self.strides
            return result

    records = []

    class Kernel:
        def __init__(self, name):
            self.__name__ = name

        def __getitem__(self, grid):
            def call(*args, **kwargs):
                records.append((self.__name__, grid, args, kwargs))

            return call

    prefix = "vllm_sail.models.step5.ops."
    monkeypatch.setitem(
        sys.modules,
        prefix + "indexer_per_token_sm80",
        SimpleNamespace(_indexer_per_token_sm80=Kernel("sm80")),
    )
    monkeypatch.setitem(
        sys.modules,
        prefix + "indexer_per_token",
        SimpleNamespace(_dsa_indexer_qknorm_rope_kernel_per_token=Kernel("sm89")),
    )
    torch = SimpleNamespace(
        Tensor=Tensor,
        bfloat16="bf16",
        float16="half",
        float32="float",
        float8_e4m3fn="fp8",
        uint8="byte",
        int32="i32",
        int64="i64",
    )
    namespace = {
        "torch": torch,
        "current_platform": _platform(capability),
        "envs": SimpleNamespace(VLLM_SAIL_STEP5_INDEXER_PER_TOKEN=enabled),
    }
    path = ROOT / "vllm_sail/models/step5/ops/soft_fp8.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "ByteFP8Launch"
    )
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
    )
    launcher = namespace["ByteFP8Launch"](
        Kernel("upstream"), Kernel("baseline"), (8,), optimize_indexer=True
    )
    args = [
        Tensor((tokens, heads * 256)),
        Tensor((tokens, 256)),
        Tensor((tokens, heads), "float"),
        *[Tensor((256,)) for _ in range(3)],
        Tensor((37, 64)),
        Tensor((tokens,), "i64"),
        Tensor((1, tokens, 8, 256), "fp8"),
        Tensor((tokens, 1, 256)),
        Tensor((1, tokens, 8), "float"),
        *([None] * 5),
        False,
        0,
        0,
        0,
        8,
        0,
        8,
        heads * 256,
        256,
        heads,
        heads,
        8,
        1,
        tokens,
        64,
        64,
        1e-6,
        1.0,
        False,
    ]
    return launcher, args, records


@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize("tokens", [1023, 1024, 1025, 2048, 11264, 11265])
@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_sm80_indexer_reuses_switch_and_measured_bounds(
    monkeypatch, heads, tokens, half, enabled
):
    launch, args, records = _indexer_fixture(
        monkeypatch, heads=heads, tokens=tokens, enabled=enabled
    )
    if half:
        args[8].dtype = "half"
    launch[(tokens, 9)](*args, enable_fp_fusion=False)
    name, grid, received, kwargs = records[0]
    fast = (
        enabled
        and 1024 <= tokens <= 11264
        and not (heads == 8 and not half and tokens < 2048)
    )
    assert name == ("sm80" if fast else "baseline")
    assert received[8].dtype == ("half" if half else "byte")
    if fast:
        assert grid == (tokens,)
        assert kwargs == {"num_warps": 1, "enable_fp_fusion": False}
        assert received[-1] == 1
    else:
        assert grid == (9, tokens)
        assert kwargs["SLOT_FIRST"] is True
        assert kwargs["num_warps"] == 1


@pytest.mark.parametrize("slot,value", [(16, True), (27, 16), (33, 0.0)])
def test_sm80_indexer_unknown_semantics_keep_baseline(monkeypatch, slot, value):
    launch, args, records = _indexer_fixture(monkeypatch)
    args[slot] = value
    launch[(2048, 9)](*args, enable_fp_fusion=False)
    assert records[0][0] == "baseline"


@pytest.mark.parametrize(
    "slot,attribute,value",
    [
        (0, "dtype", "half"),
        (8, "contiguous", False),
        (7, "dtype", "float"),
        (6, "strides", (128, 2)),
        (2, "strides", (4, 2)),
    ],
)
def test_sm80_indexer_unverified_dtype_layout_keep_baseline(
    monkeypatch, slot, attribute, value
):
    launch, args, records = _indexer_fixture(monkeypatch)
    setattr(args[slot], attribute, value)
    launch[(2048, 9)](*args, enable_fp_fusion=False)
    assert records[0][0] == "baseline"


@pytest.mark.parametrize("capability", [80, 89])
@pytest.mark.parametrize("tokens", [65535, 65536])
def test_indexer_baseline_does_not_put_large_tokens_on_second_axis(
    monkeypatch, capability, tokens
):
    launch, args, records = _indexer_fixture(
        monkeypatch, tokens=tokens, capability=capability, enabled=False
    )
    launch[(tokens, 9)](*args, enable_fp_fusion=False)
    name, grid, _, kwargs = records[0]
    assert name == "baseline"
    assert grid == ((9, tokens) if tokens <= 65535 else (tokens, 9))
    assert kwargs["SLOT_FIRST"] == (tokens <= 65535)
    assert grid[1] <= 65535


def test_sm89_indexer_retains_per_token_configuration(monkeypatch):
    launch, args, records = _indexer_fixture(monkeypatch, capability=89)
    launch[(2048, 9)](*args, enable_fp_fusion=False)
    name, grid, _, kwargs = records[0]
    assert name == "sm89"
    assert grid == (2048,)
    assert kwargs["BLOCK_T"] == 1
    assert kwargs["num_warps"] == 1


@pytest.mark.parametrize(
    "capability,name,prefill,reason",
    [
        ((8, 0), "PPU-ZW810E", True, None),
        ((8, 0), "PPU-ZW810E", False, None),
        ((8, 9), "ZW-M890P", True, None),
        ((8, 9), "ZW-M890P", False, None),
        ((8, 9), "ZW-M890L", True, None),
        ((8, 9), "ZW-M890L", False, None),
        ((8, 9), "other", True, None),
        ((8, 9), "other", False, None),
        ((9, 0), "other", True, "unsupported_capability"),
        ((9, 0), "other", False, "unsupported_capability"),
    ],
)
def test_sm80_and_sm89_admission_covers_both_phases(capability, name, prefill, reason):
    path = ROOT / "vllm_sail/models/step5/ops/dsa_native.py"
    namespace = {
        "torch": SimpleNamespace(
            device=lambda _: SimpleNamespace(type="cuda"),
            cuda=SimpleNamespace(
                get_device_capability=lambda _: capability,
                get_device_name=lambda _: name,
            ),
        )
    }
    check = _load(path, "device_reason", namespace)
    assert check("cuda:0", prefill=prefill) == reason


@pytest.mark.parametrize(
    "capability,kind", [((8, 0), "prefill_sm80"), ((8, 9), "prefill")]
)
@pytest.mark.parametrize("available", [False, True])
def test_sm80_prefill_requires_its_own_compiled_op(
    monkeypatch, capability, kind, available
):
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_FP8", "0")
    path = ROOT / "vllm_sail/models/step5/ops/dsa_native.py"
    queried = []
    namespace = {
        "_INT_MAX": 2147483647,
        "valid_scale": lambda _: True,
        "device_reason": lambda *a, **k: None,
        "torch": SimpleNamespace(
            bfloat16="bf16",
            cuda=SimpleNamespace(get_device_capability=lambda _: capability),
        ),
        "compiled_op": lambda selected: (
            queried.append(selected) or (object() if available else None)
        ),
    }
    _load(path, "prefill_op_kind", namespace)
    candidate = _load(path, "candidate_reason", namespace)
    assert candidate((512, 16, 192), "bf16", "cuda:0", 64, 513, 0.1) == (
        None if available else "missing_op"
    )
    assert queried == [kind]


def test_sm80_fp8_prefill_setting_keeps_reference_fallback(monkeypatch):
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_FP8", "1")
    path = ROOT / "vllm_sail/models/step5/ops/dsa_native.py"
    namespace = {
        "_INT_MAX": 2147483647,
        "valid_scale": lambda _: True,
        "device_reason": lambda *a, **k: None,
        "prefill_op_kind": lambda _: "prefill_sm80",
        "torch": SimpleNamespace(bfloat16="bf16"),
    }
    candidate = _load(path, "candidate_reason", namespace)
    assert (
        candidate((512, 16, 192), "bf16", "cuda:0", 64, 513, 0.1) == "sm80_fp8_prefill"
    )


@pytest.mark.parametrize(
    "capability,prefill_kind,decode_kind",
    [((8, 0), "prefill_sm80", "decode_sm80"), ((8, 9), "prefill", "decode")],
)
def test_decode_selects_the_device_kernel_family(capability, prefill_kind, decode_kind):
    path = ROOT / "vllm_sail/models/step5/ops/dsa_native.py"
    namespace = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(get_device_capability=lambda _: capability)
        )
    }
    assert _load(path, "prefill_op_kind", namespace)("cuda:0") == prefill_kind
    assert _load(path, "decode_op_kind", namespace)("cuda:0") == decode_kind


def test_sm80_missing_launchers_report_no_compiled_op(monkeypatch):
    pytest.importorskip("torch")
    from vllm_sail.models.step5.ops import dsa_sm80

    monkeypatch.setattr(dsa_sm80, "_load", lambda: None)
    monkeypatch.setattr(dsa_sm80, "_LIBRARY", [])
    assert dsa_sm80.library() is None
    assert dsa_sm80.compiled_op("prefill_sm80") is None
    assert dsa_sm80.compiled_op("decode_sm80") is None


def _prefill_protocol_fixture(batch, capability=(8, 0)):
    """Execute the consumer's real host checks with pointer-distinct fake storage."""
    import math

    class Tensor:
        def __init__(self, shape, dtype="bf16", storage=None, offset=0):
            self.shape, self.dtype = tuple(shape), dtype
            self.ndim, self.is_cuda, self.device, self.layout = (
                len(shape),
                True,
                "cuda:0",
                "strided",
            )
            self.storage = {} if storage is None else storage
            self.offset = offset

        def numel(self):
            return math.prod(self.shape)

        def stride(self, axis):
            return math.prod(self.shape[axis + 1 :])

        def data_ptr(self):
            return id(self.storage) * 128 + self.offset * 8

        def is_contiguous(self):
            return True

        def __getitem__(self, index):
            start, end, step = index.indices(self.shape[0])
            assert step == 1
            return Tensor(
                (end - start, *self.shape[1:]),
                self.dtype,
                self.storage,
                self.offset + start * self.stride(0),
            )

        def copy_(self, other):
            for i in range(self.numel()):
                self.storage[self.offset + i] = other.storage.get(other.offset + i, 0)

        def fill_(self, value):
            for i in range(self.numel()):
                self.storage[self.offset + i] = value
            return self

        def values(self):
            return [self.storage.get(self.offset + i, 0) for i in range(self.numel())]

    torch = SimpleNamespace(
        bfloat16="bf16",
        int32="i32",
        int64="i64",
        strided="strided",
        device=lambda _: SimpleNamespace(type="cuda"),
        cuda=SimpleNamespace(
            get_device_capability=lambda _: capability,
            get_device_name=lambda _: "ZW-M890P",
        ),
        _C=SimpleNamespace(_overlaps=lambda a, b: a.storage is b.storage),
        empty=lambda shape, dtype, device: Tensor(shape, dtype),
    )
    path = ROOT / "vllm_sail/models/step5/ops/dsa_native.py"
    nodes = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef | ast.ClassDef)
    ]
    namespace = {"torch": torch, "math": math, "_INT_MAX": 2147483647}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    calls = []

    def op(*args):
        calls.append(args[2].values())
        args[7].fill_(1)

    namespace.update(
        compiled_op=lambda kind: op,
        record_submission=lambda kind: None,
        _submit_attention=lambda function, kind, *args: function(*args),
        _upload_tiles=lambda rows, device: Tensor((2, len(rows[0])), "i32"),
    )
    q, cache, table = (
        Tensor((5, 8, 192)),
        Tensor((128, 1, 64, 384)),
        Tensor((2, 128), "i32"),
    )
    output, positions, owners = (
        Tensor((7, 8, 192)),
        Tensor((5,), "i64"),
        Tensor((5,), "i64"),
    )
    plan = namespace["NativePrefill"](
        q.shape, q.device, [4096, 4097, 4098, 4000, 4001], 3, 0.1, batch_attention=batch
    )
    plan.positions, plan.owners, plan.chunk_rows = positions, owners, (2, 3)
    assert plan.bind(q, cache, table, [0, 3, 5], output, None, None) is None
    return SimpleNamespace(
        plan=plan,
        q=q,
        cache=cache,
        table=table,
        owners=owners,
        output=output,
        selected=Tensor((3, 3), "i64"),
        calls=calls,
        namespace=namespace,
    )


@pytest.mark.parametrize("capability", [(8, 0), (8, 9)])
@pytest.mark.parametrize("batch", [False, True])
def test_prefill_chunks_keep_selection_after_reused_buffer_and_release(
    batch, capability
):
    data = _prefill_protocol_fixture(batch, capability)
    p = data.plan
    data.selected.fill_(11)
    p.prepare_chunk(
        0, data.q[:2], data.cache, data.selected[:2], data.table, data.owners[:2]
    )
    assert len(data.calls) == (0 if batch else 1)
    data.selected.fill_(22)
    p.prepare_chunk(
        2, data.q[2:5], data.cache, data.selected, data.table, data.owners[2:5]
    )
    p.finish(data.q, data.cache, data.output[:5])
    assert data.calls == ([[11] * 6 + [22] * 9] if batch else [[11] * 6, [22] * 9])
    assert data.output[5:7].values() == [0] * (2 * 8 * 192)
    with pytest.raises(RuntimeError, match="already finished"):
        p.finish(data.q, data.cache, data.output[:5])
    p.release()
    assert p._bound is None and p._batch is None
    assert (
        p.bind(data.q, data.cache, data.table, [0, 3, 5], data.output, None, None)
        is None
    )


@pytest.mark.parametrize("error", ["incomplete", "out_of_order", "wrong_view", "dtype"])
def test_sm80_prefill_invalid_chunk_never_submits(error):
    data = _prefill_protocol_fixture(True)
    p = data.plan
    if error == "incomplete":
        with pytest.raises(RuntimeError, match="incomplete"):
            p.finish(data.q, data.cache, data.output[:5])
    elif error == "out_of_order":
        with pytest.raises(RuntimeError, match="lifecycle"):
            p.prepare_chunk(
                2, data.q[2:5], data.cache, data.selected, data.table, data.owners[2:5]
            )
    else:
        query = data.q[:2]
        if error == "wrong_view":
            query.storage = {}
        else:
            data.selected.dtype = "i32"
        with pytest.raises(ValueError, match="bound batch|selection contract"):
            p.prepare_chunk(
                0, query, data.cache, data.selected[:2], data.table, data.owners[:2]
            )
    assert not data.calls


def test_sm80_prefill_missing_op_rejects_before_binding():
    data = _prefill_protocol_fixture(True)
    data.plan.release()
    data.namespace["compiled_op"] = lambda kind: None
    reason = data.plan.bind(
        data.q, data.cache, data.table, [0, 3, 5], data.output, None, None
    )
    assert reason == "missing_op"
    assert data.plan._bound is None and data.plan._batch is None
    assert not data.calls


def test_sm80_prefill_failed_batch_launch_cannot_be_retried():
    data = _prefill_protocol_fixture(True)
    plan = data.plan
    data.selected.fill_(11)
    plan.prepare_chunk(
        0, data.q[:2], data.cache, data.selected[:2], data.table, data.owners[:2]
    )
    plan.prepare_chunk(
        2, data.q[2:5], data.cache, data.selected, data.table, data.owners[2:5]
    )
    launches = []

    def fail(*args):
        launches.append(args)
        raise RuntimeError("native launch failed")

    data.namespace["compiled_op"] = lambda kind: fail
    with pytest.raises(RuntimeError, match="native launch failed"):
        plan.finish(data.q, data.cache, data.output[:5])
    with pytest.raises(RuntimeError, match="already finished"):
        plan.finish(data.q, data.cache, data.output[:5])
    assert len(launches) == 1
    assert not data.calls
    plan.release()
    assert plan._bound is None and plan._batch is None


@pytest.mark.parametrize(
    "capability,heads,half,accepted",
    [
        ((8, 0), 4, False, True),
        ((8, 0), 16, True, True),
        ((8, 9), 8, False, True),
        ((8, 9), 8, True, False),
        ((8, 9), 16, False, False),
    ],
)
def test_grouped_plan_storage_and_architecture_admission(
    monkeypatch, capability, heads, half, accepted
):
    import sys

    path = ROOT / "vllm_sail/models/step5/ops/score_pipeline.py"
    calls = []
    torch = SimpleNamespace(
        cuda=SimpleNamespace(get_device_capability=lambda _: capability)
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    metadata = SimpleNamespace(
        slot_mapping=SimpleNamespace(device="cuda:0", is_cuda=True),
        num_actual_reqs=1,
    )

    class Starts:
        is_cuda = False

        def __getitem__(self, key):
            return self

        def tolist(self):
            return [0, 256]

    metadata.query_start_loc_cpu = Starts()
    meta = SimpleNamespace(current=SimpleNamespace(numel=lambda: 256), selected=None)
    runtime = (None, None, 1024, None, [meta], None, None, None, None)

    def plan(*args, **kwargs):
        calls.append(kwargs)
        return "plan"

    attach = _load(
        path,
        "attach_packed_plan",
        dict(
            envs=SimpleNamespace(VLLM_STEP5_INDEXER_FP8_AS_FP16=half),
            compact_enabled=lambda: True,
            _PACKED_ATTRIBUTE="plan",
            _EXPERIMENT=SimpleNamespace(get=lambda: False),
            PackedScorePlan=plan,
        ),
    )
    assert attach(metadata, runtime, True, heads) is runtime
    assert bool(calls) is accepted
    if accepted:
        assert calls == [{"group_rows": 4 if capability == (8, 0) else None}]
    metadata.slot_mapping.is_cuda = False
    calls.clear()
    attach(metadata, runtime, True, heads)
    assert not calls


@pytest.mark.parametrize(
    "shape,stride,dtype,wide,accepted",
    [
        ((1,), 2, "i32", False, True),
        ((2,), 2, "i32", False, False),
        ((2,), 1, "i32", False, True),
        ((1,), 2, "i64", False, False),
        ((1,), 2, "i64", True, True),
        ((1, 32), 2, "i32", False, False),
    ],
)
def test_single_pair_tail_accepts_contiguous_view_with_unused_stride(
    monkeypatch, shape, stride, dtype, wide, accepted
):
    import sys

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(int32="i32", int64="i64"))
    validate = _load(
        ROOT / "vllm_sail/models/step5/ops/score_pipeline.py", "_integer_tensor", {}
    )
    tensor = SimpleNamespace(
        shape=shape, dtype=dtype, device="cuda:0", stride=lambda _: stride
    )
    assert validate(tensor, shape, "cuda:0", wide=wide) is accepted
    tensor.device = "cpu"
    assert not validate(tensor, shape, "cuda:0", wide=wide)


@pytest.mark.parametrize(
    "capability,heads,mode,expected",
    [
        ((8, 0), 4, "v2", True),
        ((8, 0), 16, "v2", True),
        ((8, 0), 8, "v1", False),
        ((8, 0), 8, "v3", False),
        ((8, 9), 8, "v2", True),
        ((8, 9), 16, "v2", False),
    ],
)
def test_layer_compact_preserves_v1_and_sm89_contract(
    monkeypatch, capability, heads, mode, expected
):
    import sys

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(get_device_capability=lambda _: capability)
        ),
    )
    path = ROOT / "vllm_sail/models/step5/ops/score_pipeline.py"
    compact = _load(path, "_layer_compact", {})
    query = SimpleNamespace(device="cuda:0", stride=lambda _: 256)
    assert compact(query, (0, 256), 1024, heads, mode) is expected
    assert not compact(query, (0, 255), 1024, heads, mode)
    assert not compact(query, (0, 256), 512, heads, mode)


@pytest.mark.parametrize("capability", [(8, 0), (8, 9)])
@pytest.mark.parametrize("heads", [4, 8, 16])
@pytest.mark.parametrize("half", [False, True])
def test_grouped_dispatch_keeps_architecture_specific_defaults(
    monkeypatch, capability, heads, half
):
    import sys

    calls = []
    path = ROOT / "vllm_sail/models/step5/ops/sparse_attention_opt.py"
    prefix = "vllm_sail.models.step5.ops"

    def sm80(*args, **config):
        calls.append(config)
        return "scores"

    monkeypatch.setitem(
        sys.modules,
        prefix + ".grouped_scores_sm80",
        SimpleNamespace(grouped_paged_logits_sm80=sm80),
    )
    query = SimpleNamespace(
        is_cuda=True,
        device="cuda:0",
        shape=(256, 1, heads, 256),
        dtype="fp16" if half else "byte",
        stride=lambda _: 256,
    )
    weights = SimpleNamespace(shape=(256, 1, heads), stride=lambda _: heads)
    spans = SimpleNamespace(shape=(64, 3))
    packed = SimpleNamespace(stride=lambda _: 8320)
    lengths = SimpleNamespace(stride=lambda _: 1)
    namespace = dict(
        __package__=prefix,
        torch=SimpleNamespace(
            float32="fp32",
            float16="fp16",
            empty=lambda *a, **k: "scores",
            cuda=SimpleNamespace(get_device_capability=lambda _: capability),
        ),
        triton=SimpleNamespace(cdiv=lambda x, y: (x + y - 1) // y),
        _grouped_scores_sm89="sm89",
        _submit_scores=lambda *a: calls.append(a),
    )
    launch = _load(path, "grouped_paged_logits", namespace)
    assert (
        launch(query, weights, packed, lengths, spans, 8192, 256, heads, 1) == "scores"
    )
    if capability == (8, 0):
        assert calls == [
            dict(
                group_rows=4,
                tile=64 if half else 32,
                grid_cap=8,
                warps=8 if heads == 16 and not half else 4,
                groups=1,
            )
        ]
    else:
        assert calls[0][0] == "sm89"
        assert calls[0][1] == (64, 32)
        assert calls[0][3] == {
            "num_warps": 2,
            "UNIT_SCALES_H4": False,
            "NARROW_PAGE_OFFSETS": False,
            "BULK_TAIL": False,
        }
        assert calls[0][2][14:18] == (heads, 1, 64 // heads, 32)
    calls.clear()
    assert (
        launch(
            query,
            weights,
            packed,
            lengths,
            spans,
            8192,
            256,
            heads,
            1,
            tile=32,
            grid_cap=16,
            warps=4,
        )
        == "scores"
    )
    if capability == (8, 0):
        assert calls == [dict(group_rows=4, tile=32, grid_cap=16, warps=4, groups=1)]
    else:
        assert calls[0][0] == "sm89"
        assert calls[0][1] == (64, 16)
        assert calls[0][3] == {
            "num_warps": 4,
            "UNIT_SCALES_H4": False,
            "NARROW_PAGE_OFFSETS": False,
            "BULK_TAIL": False,
        }
