# SPDX-License-Identifier: Apache-2.0
"""QuantFP8 dispatch without torch, vLLM, model config or a GEMM backend."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest

from benchmarks.kernels import benchmark_per_token_fp8 as bench
from tests.support.source import function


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
    envs = NS(VLLM_SAIL_USE_OPT_TOKEN_GROUP_QUANT=False)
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
