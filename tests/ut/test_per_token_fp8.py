# SPDX-License-Identifier: Apache-2.0
"""CPU tests for per-token FP8 dispatch and the benchmark harness."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest

from benchmarks.kernels import benchmark_per_token_fp8 as bench
from tests.support.source import function

ROOT = Path(__file__).parents[2]


def _load(relative):
    spec = importlib.util.spec_from_file_location("_row_quant_test", ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def quant_patch(modules, monkeypatch):
    from vllm_sail import envs

    calls = []

    class QuantFP8:
        use_per_token_if_dynamic = True
        static = False
        num_token_padding = None
        is_group_quant = False

        def forward_cuda(self, *args):
            calls.append(("upstream", args))
            return "upstream"

    platform = NS(ppu=True)
    platform.is_ppu = lambda: platform.ppu
    modules("torch", float8_e4m3fn="e4m3")
    modules("vllm.platforms", current_platform=platform)
    provider = modules(
        "vllm.model_executor.layers.quantization.input_quant_fp8",
        QuantFP8=QuantFP8,
        _FP8_DTYPE="e4m3",
    )
    native = modules(
        "vllm_sail._custom_ops",
        can_row_quant=lambda x: x == "supported",
        row_quant_fp8=lambda x, upper: calls.append(("native", (x, upper))) or "native",
    )
    modules("vllm_sail", envs=envs)
    monkeypatch.setenv("VLLM_SAIL_OPT_PER_TOKEN_FP8", "1")
    monkeypatch.setenv("VLLM_SAIL_USE_OPT_TOKEN_GROUP_QUANT", "0")
    patched = _load("vllm_sail/patch/enhancement/fp8_quant.py")
    assert provider.QuantFP8.forward_cuda is patched.forward_cuda
    return QuantFP8(), platform, provider, native, calls


def test_per_token_dispatch_preserves_upper_bound(quant_patch):
    quant, _, _, _, calls = quant_patch
    upper = object()
    assert quant.forward_cuda("supported", scale_ub=upper) == "native"
    assert calls == [("native", ("supported", upper))]


@pytest.mark.parametrize(
    "case",
    [
        "disabled",
        "non_ppu",
        "static",
        "per_tensor",
        "padding",
        "scale",
        "dtype",
        "input",
        "group",
    ],
)
def test_per_token_fallback_preserves_upstream_arguments(
    quant_patch, monkeypatch, case
):
    quant, platform, provider, _, calls = quant_patch
    x, scale, upper = "supported", None, object()
    if case == "disabled":
        monkeypatch.setenv("VLLM_SAIL_OPT_PER_TOKEN_FP8", "0")
    elif case == "non_ppu":
        platform.ppu = False
    elif case == "static":
        quant.static = True
    elif case == "per_tensor":
        quant.use_per_token_if_dynamic = False
    elif case == "padding":
        quant.num_token_padding = 256
    elif case == "scale":
        scale = object()
    elif case == "dtype":
        provider._FP8_DTYPE = "e5m2"
    elif case == "group":
        quant.is_group_quant = True
    else:
        x = "unsupported"
    assert quant.forward_cuda(x, scale, upper, True) == "upstream"
    assert calls == [("upstream", (x, scale, upper, True))]


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize(
    "case", ["valid", "cpu", "fp16", "rank", "stride", "width", "rows"]
)
def test_native_admission_rejects_unsupported_inputs(modules, available, case):
    modules(
        "torch",
        bfloat16="bf16",
        compiler=NS(assume_constant_result=lambda fn: fn),
    )
    ops = _load("vllm_sail/_custom_ops.py")
    ops._row_quant_available = lambda: available
    x = NS(
        device=NS(type="cpu" if case == "cpu" else "cuda"),
        dtype="fp16" if case == "fp16" else "bf16",
        ndim=3 if case == "rank" else 2,
        is_contiguous=lambda: case != "stride",
        shape=(2**31 if case == "rows" else 32, 127 if case == "width" else 5120),
    )
    assert ops.can_row_quant(x) is (available and case == "valid")


@pytest.mark.parametrize(
    "width,expected", [(4608, True), (16384, True), (16416, False), (48, False)]
)
def test_fused_admission_checks_half_width(modules, width, expected):
    modules("torch", bfloat16="bf16", compiler=NS(assume_constant_result=lambda fn: fn))
    ops = _load("vllm_sail/_custom_ops.py")
    ops._row_quant_available = lambda: True
    x = NS(
        device=NS(type="cuda"),
        dtype="bf16",
        ndim=2,
        is_contiguous=lambda: True,
        shape=(32, width),
    )
    assert ops.can_row_quant(x, fused=True) is expected


@pytest.mark.parametrize(
    "ppu,extension,symbol",
    [(False, True, True), (True, False, True), (True, True, False), (True, True, True)],
)
def test_old_wheels_and_other_platforms_do_not_advertise_native_quant(
    modules, ppu, extension, symbol
):
    modules(
        "torch",
        compiler=NS(assume_constant_result=lambda fn: fn),
        ops=NS(_ppu_C=NS(**({"row_quant_fp8_out": object()} if symbol else {}))),
    )
    modules("vllm_sail.utils.deep_gemm", is_ppu_15=lambda: ppu)
    ops = _load("vllm_sail/_custom_ops.py")
    ops._ext_loaded = lambda name: extension
    assert ops._row_quant_available() is (ppu and extension and symbol)


@pytest.mark.parametrize("rows", [0, 32])
@pytest.mark.parametrize("limit,width", [(None, 4608), (6.13, 2304)])
def test_row_quant_allocates_outputs_and_forwards_native_arguments(
    modules, rows, limit, width
):
    calls = []
    modules(
        "torch",
        compiler=NS(assume_constant_result=lambda fn: fn),
        ops=NS(_ppu_C=NS(row_quant_fp8_out=lambda *args: calls.append(args))),
        bfloat16="bf16",
        float8_e4m3fn="e4m3",
        float32="fp32",
    )
    ops = _load("vllm_sail/_custom_ops.py")
    ops._ext_state["_C"] = True
    ops._row_quant_available = lambda: True
    x = NS(
        shape=(rows, 4608),
        device=NS(type="cuda"),
        dtype="bf16",
        ndim=2,
        is_contiguous=lambda: True,
        new_empty=lambda shape, dtype: (shape, dtype),
    )
    assert ops.can_row_quant(x, fused=limit is not None)
    upper = object()
    quant, scales = ops.row_quant_fp8(x, upper, swiglu_limit=limit)
    assert quant == ((rows, width), "e4m3")
    assert scales == ((rows, 1), "fp32")
    assert calls == [(x, upper, limit, quant, scales)]


@pytest.mark.parametrize(
    "case", ["supported", "disabled", "activation", "weight", "dispatch", "padding"]
)
def test_down_projection_exposes_only_compatible_quantization_key(case):
    envs = NS(VLLM_SAIL_FUSE_SHARED_SILU_FP8=case != "disabled")
    method = object()
    kernel = NS(
        _sp_input_key=None,
        config=NS(
            activation_quant_key="tensor" if case == "activation" else "token",
            weight_quant_key="tensor" if case == "weight" else "channel",
        ),
        quant_fp8=NS(
            _forward_method=object() if case == "dispatch" else method,
            forward_cuda=method,
            num_token_padding=256 if case == "padding" else None,
        ),
    )
    key = function(
        "vllm_sail/model_executor/kernels/linear/scaled_mm/ppu.py",
        "PPUDeepGemmFP8ScaledMMLinearKernel.input_quant_key",
        {
            "ppu_envs": envs,
            "kFp8DynamicTokenSym": "token",
            "kFp8StaticChannelSym": "channel",
        },
    )
    assert key(kernel) == ("token" if case == "supported" else None)


@pytest.fixture
def dispatch(monkeypatch):
    original = Mock()
    fast = Mock()
    monkeypatch.setitem(
        sys.modules, "vllm_sail._custom_ops", NS(per_token_fp8_quant=fast)
    )
    torch = NS(
        bfloat16="bf16",
        float8_e4m3fn="e4m3",
        compiler=NS(is_compiling=lambda: False),
        cuda=NS(current_device=lambda: 0),
    )
    platform = NS(
        is_ppu=lambda: True,
        is_device_capability=lambda cap, device_id: cap == (8, 9) and device_id == 0,
    )
    envs = NS(
        VLLM_SAIL_OPT_PER_TOKEN_FP8=False,
        VLLM_SAIL_USE_OPT_TOKEN_GROUP_QUANT=False,
    )
    module = NS(_FP8_DTYPE="e4m3")
    forward = function(
        "vllm_sail/patch/enhancement/fp8_quant.py",
        "forward_cuda",
        {
            "current_platform": platform,
            "ppu_envs": envs,
            "_original": original,
            "_quant": module,
            "torch": torch,
            "can_row_quant": lambda x: False,
        },
    )
    x = NS(
        ndim=2,
        shape=(1024, 6144),
        dtype="bf16",
        is_contiguous=lambda: True,
        is_cuda=True,
        device=NS(index=0),
    )
    quant = NS(
        is_group_quant=False,
        static=False,
        use_per_token_if_dynamic=True,
        num_token_padding=None,
        use_ue8m0=True,
    )
    return NS(
        forward=forward,
        original=original,
        fast=fast,
        x=x,
        quant=quant,
        envs=envs,
        platform=platform,
        module=module,
        compiler=torch.compiler,
        cuda=torch.cuda,
    )


@pytest.mark.parametrize("rows", [0, 1, 511, 1025])
@pytest.mark.parametrize("width", [1, 2, 4, 8, 16, 384, 1040, 4096, 6143, 6144, 65536])
def test_m890_uses_hggc_by_default_for_runtime_widths(dispatch, rows, width):
    d = dispatch
    d.x.shape = (rows, width)
    assert d.forward(d.quant, d.x) is d.fast.return_value
    d.fast.assert_called_once_with(d.x)
    d.original.assert_not_called()


def test_unavailable_opt_in_row_quant_keeps_default_hggc(dispatch):
    d = dispatch
    d.envs.VLLM_SAIL_OPT_PER_TOKEN_FP8 = True
    assert d.forward(d.quant, d.x) is d.fast.return_value
    d.fast.assert_called_once_with(d.x)
    d.original.assert_not_called()


@pytest.mark.parametrize("m890_index", [0, 1])
def test_dispatch_uses_input_device_capability(dispatch, m890_index):
    d = dispatch
    d.cuda.current_device = lambda: 1
    d.x.device.index = 1
    d.platform.is_device_capability = Mock(
        side_effect=lambda cap, device_id=0: cap == (8, 9) and device_id == m890_index
    )
    result = d.forward(d.quant, d.x)
    d.platform.is_device_capability.assert_called_once_with((8, 9), device_id=1)
    assert result is (d.fast if m890_index == 1 else d.original).return_value


@pytest.mark.parametrize(
    "target,change",
    [
        ("quant", {"static": True}),
        ("quant", {"use_per_token_if_dynamic": False}),
        ("quant", {"is_group_quant": True}),
        ("quant", {"num_token_padding": 2048}),
        ("platform", {"is_ppu": lambda: False}),
        ("platform", {"is_device_capability": lambda cap, device_id: False}),
        ("module", {"_FP8_DTYPE": "e4m3fnuz"}),
        ("x", {"ndim": 3}),
        ("x", {"shape": (1024, 0)}),
        ("x", {"dtype": "float16"}),
        ("x", {"is_contiguous": lambda: False}),
        ("x", {"is_cuda": False}),
        ("x", {"device": NS(index=1)}),
    ],
)
def test_unsupported_inputs_preserve_original(dispatch, target, change):
    d = dispatch
    vars(getattr(d, target)).update(change)
    assert d.forward(d.quant, d.x) is d.original.return_value
    d.fast.assert_not_called()


@pytest.mark.parametrize("scale,upper", [(1.0, None), (None, 0.5)])
def test_explicit_scale_arguments_are_forwarded(dispatch, scale, upper):
    d = dispatch
    d.forward(d.quant, d.x, scale, upper, True)
    d.original.assert_called_once_with(d.quant, d.x, scale, upper, True)
    d.fast.assert_not_called()


def test_compiler_keeps_native_op_without_inspecting_symbolic_shape(dispatch):
    d = dispatch
    d.compiler.is_compiling = lambda: True
    assert d.forward(d.quant, object()) is d.original.return_value
    d.fast.assert_not_called()


def test_fused_context_takes_priority_and_is_consumed_once(dispatch, monkeypatch):
    d = dispatch
    fused = Mock(return_value=("q", "scales", "residual"))
    monkeypatch.setitem(
        sys.modules,
        "vllm_sail.model_executor.layers.quantization.utils.fused_add_rmsnorm_quant",
        NS(fused_add_rmsnorm_group_quant=fused),
    )
    d.quant._fused_rmsnorm = (object(), object(), 1e-6)
    d.quant.group_size = 128
    d.quant.column_major_scales = False
    assert d.forward(d.quant, d.x) == ("q", "scales")
    d.fast.assert_not_called()
    assert d.forward(d.quant, d.x) is d.fast.return_value
    fused.assert_called_once()


def test_group_quant_keeps_its_own_backend(dispatch, monkeypatch):
    d = dispatch
    group = Mock()
    monkeypatch.setitem(
        sys.modules,
        "vllm_sail.model_executor.layers.quantization.utils.group_quant",
        NS(per_token_group_quant_fp8_ppu_opt=group),
    )
    d.envs.VLLM_SAIL_USE_OPT_TOKEN_GROUP_QUANT = True
    d.quant.is_group_quant = True
    d.quant.use_ue8m0 = False
    d.quant.group_size = 128
    d.quant.column_major_scales = False
    d.quant.tma_aligned_scales = False
    assert d.forward(d.quant, d.x) is group.return_value
    d.fast.assert_not_called()
    d.original.assert_not_called()


def test_hggc_output_buffers():
    torch = NS(float8_e4m3fn="e4m3", float32="float32", empty_like=Mock())
    x = NS(shape=(512, 6144), new_empty=Mock())
    op = Mock()
    quantize = function(
        "vllm_sail/_custom_ops.py",
        "per_token_fp8_quant",
        {"torch": torch, "per_token_fp8_quant_op": lambda: op},
    )
    q, scales = quantize(x)
    torch.empty_like.assert_called_once_with(x, dtype="e4m3")
    x.new_empty.assert_called_once_with((512, 1), dtype="float32")
    op.assert_called_once_with(x, q, scales)


@pytest.mark.parametrize("installed", [False, True])
def test_missing_hggc_op_is_an_error(installed):
    resolve = function(
        "vllm_sail/_custom_ops.py",
        "per_token_fp8_quant_op",
        {"_ext_loaded": lambda name: installed, "torch": NS(ops=NS(_ppu_C=NS()))},
    )
    with pytest.raises(RuntimeError, match="Rebuild"):
        resolve()


def test_benchmark_eager_uses_distinct_ops_and_reuses_buffers(monkeypatch):
    args = bench.parse_args(
        ["--modes", "eager", "--warmup", "2", "--iterations", "3", "--rounds", "3"]
    )
    torch = MagicMock()
    x = torch.empty.return_value
    ref_q, q, ref_s, s = (MagicMock() for _ in range(4))
    torch.empty.side_effect = [x, ref_q, q]
    x.new_empty.side_effect = [ref_s, s]
    torch.equal.return_value = True
    reference, candidate = Mock(), Mock()
    order = []

    def measure(torch, batch, count):
        assert count == 3
        batch()
        order.append(batch.args[0].func)
        return 10 if order[-1] is reference else 4

    monkeypatch.setattr(bench, "measure", measure)
    (result,) = bench.benchmark_shape(torch, (reference, candidate), 1025, 6144, args)
    reference.assert_called_with(ref_q, x, ref_s, None)
    candidate.assert_called_with(x, q, s)
    assert reference.call_count == candidate.call_count == 2 + (2 + 3) * 3
    assert order == [reference, candidate, candidate, reference, reference, candidate]
    assert result["speedup"] == 2.5
    assert torch.equal.call_count == 8


def test_benchmark_offsets_apply_to_both_backends():
    args = bench.parse_args(
        ["--offsets", "1,0", "0,1", "3,7", "--modes", "eager", "--check-only"]
    )
    assert args.offsets == [(1, 0), (0, 1), (3, 7)]
    torch = MagicMock()
    storage = [MagicMock() for _ in range(3)]
    torch.empty.side_effect = storage
    torch.equal.return_value = True
    reference, candidate = Mock(), Mock()
    (record,) = bench.benchmark_shape(
        torch, (reference, candidate), 17, 33, args, *args.offsets[-1]
    )
    assert (record["input_offset"], record["output_offset"]) == (3, 7)
    x, ref_q, q = [buf.__getitem__.return_value.view.return_value for buf in storage]
    for buf, offset in zip(storage, (3, 7, 7), strict=False):
        buf.__getitem__.assert_called_once_with(slice(offset, None))
    assert reference.call_args.args[:2] == (ref_q, x)
    assert candidate.call_args.args[:2] == (x, q)


@pytest.mark.parametrize("offsets", ["1", "1,0,2", "0,-1", "x,2"])
def test_benchmark_rejects_invalid_offsets(offsets):
    with pytest.raises(SystemExit):
        bench.parse_args(["--offsets", offsets])


def test_benchmark_graph_times_replay_per_op():
    torch = MagicMock()
    op = Mock()
    batch = bench.make_batch(torch, op, "graph", 20)
    assert op.call_count == 20
    first, last = Mock(), Mock()
    torch.cuda.Event.side_effect = [first, last]
    first.elapsed_time.return_value = 0.5
    assert bench.measure(torch, batch, 20) == 25.0
    torch.cuda.CUDAGraph.return_value.replay.assert_called_once_with()
    last.synchronize.assert_called_once_with()


def test_benchmark_fails_before_timing_on_mismatch(monkeypatch):
    args = bench.parse_args([])
    torch = MagicMock()
    torch.equal.return_value = False
    diff = torch.ne.return_value.flatten.return_value
    diff.to.return_value.argmax.return_value.item.return_value = 0
    x = torch.empty.return_value
    x.new_empty.return_value.view.return_value.shape = (1, 1)
    timer = Mock()
    monkeypatch.setattr(bench, "measure", timer)
    with pytest.raises(AssertionError, match="scale bits"):
        bench.benchmark_shape(torch, (Mock(), Mock()), 1, 384, args)
    timer.assert_not_called()


def test_benchmark_accepts_arbitrary_widths():
    args = bench.parse_args(["--widths", "1", "257", "3328", "16384"])
    assert args.widths == [1, 257, 3328, 16384]


@pytest.mark.parametrize(
    "option", ["--rows", "--widths", "--rounds", "--iterations", "--warmup"]
)
def test_benchmark_rejects_empty_workloads(option):
    with pytest.raises(SystemExit):
        bench.parse_args([option, "0"])
