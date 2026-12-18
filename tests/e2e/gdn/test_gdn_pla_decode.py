# ruff: noqa: E402
# Plugin registration precedes imports of patched providers.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch, numerical, boundary, and performance tests for PPU SAIL PLA GDN decode.

``VLLM_SAIL_USE_PLA`` controls the PLA path; ``VLLM_PPU_USE_PLA`` is its
lower-priority alias. Real production wrappers compare community Triton and PLA
outputs and fp32 state pools:

* Packed decode uses ``k_last_packed``; regular and eligible speculative calls
  use ``k_last``.
* Non-speculative varlen references use contiguous 2D per-token slot tables;
  PLA uses 1D per-sequence final-state slots.
* bf16 states, non-128 head dimensions, and int64 accepted tokens must use Triton.
* Calls wrapping real PLA functions verify dispatch; numerical equality alone
  is not dispatch evidence.
* ``NULL_BLOCK_ID=0`` and unused slots remain unchanged; padding does not affect
  real requests.
* Performance tests use unwrapped functions and record time and memory without
  performance assertions.

This entire E2E file requires a real PPU. Environment-variable regressions also
run in device-free CPU unit tests.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("requires real PPU for native kernel parity", allow_module_level=True)
pytest.importorskip("vllm")
import vllm_sail

vllm_sail.register_out_of_tree()
pytestmark = pytest.mark.ppu


from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_sigmoid_gating_delta_rule_update,
)

from vllm_sail.attention import pla_decode as sail_cuda_pla

from ._tolerances import get_default_atol, get_default_rtol

if not current_platform.is_ppu():
    pytest.skip("requires the PPU platform", allow_module_level=True)

DEVICE = torch.device("cuda")

# Small GDN dims; K == V == 128 matches the CUDA kernel's hard requirement.
H = 4  # num key heads
HV = 8  # num value heads
K = 128  # head_k_dim
V = 128  # head_v_dim


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _requires_ppu_pla():
    """Skip unless on PPU with the SAIL ``pla`` package; return the package."""
    if not current_platform.is_ppu():
        pytest.skip("PPU SAIL CUDA PLA tests require the PPU platform")
    return pytest.importorskip("pla.decode", reason="PPU SAIL `pla` package not found")


def _force_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the wrappers onto the community Triton kernels."""
    monkeypatch.setenv("VLLM_GDN_DECODE_KERNEL", "triton")
    monkeypatch.setattr(sail_cuda_pla, "_resolved", True)
    monkeypatch.setattr(sail_cuda_pla, "_k_last_fn", None)
    monkeypatch.setattr(sail_cuda_pla, "_k_last_packed_fn", None)


def _force_cuda(
    monkeypatch: pytest.MonkeyPatch, pla_module, *, record_calls: bool = False
) -> SimpleNamespace:
    """Enable real PLA with optional call recording; keep Mock overhead out of benchmarks."""
    monkeypatch.setenv("VLLM_GDN_DECODE_KERNEL", "pla")
    monkeypatch.setenv("VLLM_SAIL_USE_PLA", "1")
    kernels = SimpleNamespace(
        k_last=pla_module.fused_sigmoid_gating_delta_rule_forward_k_last,
        k_last_packed=pla_module.fused_sigmoid_gating_delta_rule_forward_k_last_packed,
    )
    if record_calls:
        kernels.k_last = Mock(wraps=kernels.k_last)
        kernels.k_last_packed = Mock(wraps=kernels.k_last_packed)
    monkeypatch.setattr(sail_cuda_pla, "_resolved", True)
    monkeypatch.setattr(sail_cuda_pla, "_k_last_fn", kernels.k_last)
    monkeypatch.setattr(sail_cuda_pla, "_k_last_packed_fn", kernels.k_last_packed)
    return kernels


def _make_decode_inputs(
    batch: int,
    *,
    state_dtype: torch.dtype = torch.float32,
    num_slots: int | None = None,
    query_lens: list[int] | None = None,
    head_dim: int = K,
    seed: int = 0,
) -> SimpleNamespace:
    """Build GDN decode inputs mirroring the production call sites.

    q/k are [1, total, H, D], v is [1, total, HV, D] (varlen-flattened), a/b
    are [total, HV], the ssm state pool is [num_slots, HV, V, K] (k-last), and
    state slot 0 is left out of the indices (vLLM's reserved NULL_BLOCK_ID).
    """
    torch.manual_seed(seed)
    num_slots = num_slots or (batch + 1)
    query_lens = query_lens or [1] * batch
    assert len(query_lens) == batch
    total = sum(query_lens)

    q = torch.randn(1, total, H, head_dim, dtype=torch.bfloat16, device=DEVICE) * 0.1
    k = torch.randn(1, total, H, head_dim, dtype=torch.bfloat16, device=DEVICE) * 0.1
    v = torch.randn(1, total, HV, head_dim, dtype=torch.bfloat16, device=DEVICE) * 0.1
    a = torch.randn(total, HV, dtype=torch.bfloat16, device=DEVICE) * 0.1
    b = torch.randn(total, HV, dtype=torch.bfloat16, device=DEVICE) * 0.1
    A_log = torch.randn(HV, dtype=torch.float32, device=DEVICE) * 0.1
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=DEVICE) * 0.1
    ssm_state = (
        torch.randn(num_slots, HV, head_dim, head_dim, dtype=state_dtype, device=DEVICE)
        * 0.05
    )

    # Real requests occupy slots >= 1; slot 0 is the reserved null block.
    perm = torch.randperm(num_slots - 1)[:batch] + 1
    ssm_state_indices = perm.to(torch.int32).to(DEVICE)
    cu_seqlens = torch.tensor(
        [0] + list(torch.tensor(query_lens).cumsum(0).tolist()),
        dtype=torch.int32,
        device=DEVICE,
    )
    # packed layout: [q (H*D) | k (H*D) | v (HV*D)] along the last dim
    mixed_qkv = torch.cat(
        [
            q.reshape(total, H * head_dim),
            k.reshape(total, H * head_dim),
            v.reshape(total, HV * head_dim),
        ],
        dim=-1,
    ).contiguous()

    return SimpleNamespace(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        ssm_state=ssm_state,
        ssm_state_indices=ssm_state_indices,
        cu_seqlens=cu_seqlens,
        mixed_qkv=mixed_qkv,
        scale=head_dim**-0.5,
    )


def _run_packed(inp: SimpleNamespace, ssm_state: torch.Tensor) -> torch.Tensor:
    batch = inp.mixed_qkv.shape[0]
    out = torch.empty(batch, 1, HV, inp.v.shape[-1], dtype=inp.v.dtype, device=DEVICE)
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=inp.mixed_qkv,
        a=inp.a,
        b=inp.b,
        A_log=inp.A_log,
        dt_bias=inp.dt_bias,
        scale=inp.scale,
        initial_state=ssm_state,
        out=out,
        ssm_state_indices=inp.ssm_state_indices,
        use_qk_l2norm_in_kernel=True,
    )
    return out


def _run_update(
    inp: SimpleNamespace, ssm_state: torch.Tensor, **overrides
) -> torch.Tensor:
    call_kwargs = dict(
        A_log=inp.A_log,
        a=inp.a,
        b=inp.b,
        dt_bias=inp.dt_bias,
        q=inp.q,
        k=inp.k,
        v=inp.v,
        initial_state=ssm_state,
        inplace_final_state=True,
        cu_seqlens=inp.cu_seqlens,
        ssm_state_indices=inp.ssm_state_indices,
        use_qk_l2norm_in_kernel=True,
    )
    call_kwargs.update(overrides)
    o, _ = fused_sigmoid_gating_delta_rule_update(**call_kwargs)
    return o


def _assert_parity(
    cuda_out: torch.Tensor,
    triton_out: torch.Tensor,
    cuda_state: torch.Tensor,
    triton_state: torch.Tensor,
) -> None:
    # bf16 outputs: vLLM default tolerances. fp32 state pool: both kernels
    # accumulate in fp32 and differ only in softplus/exp implementation
    # details, so a non-bitwise tolerance is used.
    torch.testing.assert_close(
        cuda_out,
        triton_out,
        atol=get_default_atol(triton_out),
        rtol=get_default_rtol(triton_out),
    )
    torch.testing.assert_close(cuda_state, triton_state, atol=1e-3, rtol=1e-2)


def _bench(fn, *, warmup: int = 10, iters: int = 50) -> tuple[float, float]:
    """Return (avg milliseconds per call, peak CUDA memory in MiB)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / (1 << 20)
    return start.elapsed_time(end) / iters, peak_mib


# ---------------------------------------------------------------------------
# CUDA vs Triton numerical parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("batch", [1, 4, 32])
def test_packed_decode_cuda_matches_triton(
    monkeypatch: pytest.MonkeyPatch, batch: int
) -> None:
    pla_module = _requires_ppu_pla()
    inp = _make_decode_inputs(batch, state_dtype=torch.float32, seed=batch)

    _force_triton(monkeypatch)
    state_t = inp.ssm_state.clone()
    out_t = _run_packed(inp, state_t)

    calls = _force_cuda(monkeypatch, pla_module, record_calls=True)
    state_c = inp.ssm_state.clone()
    out_c = _run_packed(inp, state_c)

    calls.k_last_packed.assert_called_once()
    calls.k_last.assert_not_called()
    assert calls.k_last_packed.call_args.args[-1] is False
    _assert_parity(out_c, out_t, state_c, state_t)


@pytest.mark.parametrize(
    "query_lens",
    [
        [1, 1, 1, 1],  # pure decode batch
        [2, 1, 3],  # varlen (mixed token counts per request)
    ],
)
def test_update_cuda_matches_triton(
    monkeypatch: pytest.MonkeyPatch, query_lens: list[int]
) -> None:
    pla_module = _requires_ppu_pla()
    batch = len(query_lens)
    inp = _make_decode_inputs(
        batch, state_dtype=torch.float32, query_lens=query_lens, seed=sum(query_lens)
    )
    # Non-speculative PLA uses one final-state slot per sequence; in-place
    # Triton reads a slot per token. Repeating a slot across each row yields
    # the same final state without cross-sequence writes. Allocate contiguous
    # storage: expand's zero token stride is invalid because Triton writeback
    # does not multiply by that stride.
    reference_indices = inp.ssm_state_indices[:, None].repeat(1, max(query_lens))
    assert reference_indices.shape == (batch, max(query_lens))
    assert reference_indices.is_contiguous()
    assert reference_indices.stride(1) == 1
    assert inp.ssm_state_indices.unique().numel() == batch
    for row, length in zip(reference_indices, query_lens, strict=False):
        assert row[:length].numel() == length
        assert torch.all(row == row[0])

    _force_triton(monkeypatch)
    state_t = inp.ssm_state.clone()
    out_t = _run_update(inp, state_t, ssm_state_indices=reference_indices)

    calls = _force_cuda(monkeypatch, pla_module, record_calls=True)
    state_c = inp.ssm_state.clone()
    out_c = _run_update(inp, state_c)

    calls.k_last.assert_called_once()
    calls.k_last_packed.assert_not_called()
    assert calls.k_last.call_args.args[10] is inp.ssm_state_indices
    assert calls.k_last.call_args.args[15] is False
    assert calls.k_last.call_args.args[-1] is False
    _assert_parity(out_c, out_t, state_c, state_t)
    torch.testing.assert_close(state_t[0], inp.ssm_state[0], atol=0, rtol=0)
    torch.testing.assert_close(state_c[0], inp.ssm_state[0], atol=0, rtol=0)


@pytest.mark.parametrize(("batch", "is_kda"), [(64, False), (16, True)])
def test_pla_miss_flattened_decode_matches_triton(monkeypatch, batch, is_kda):
    """Force a pre-launch miss regardless of the installed PLA tile coverage."""
    pla_module = _requires_ppu_pla()
    inp = _make_decode_inputs(batch, seed=17)
    if is_kda:
        inp.a = torch.randn(batch, HV, K, device=DEVICE, dtype=inp.q.dtype)
        inp.dt_bias = torch.randn(HV, K, device=DEVICE, dtype=inp.q.dtype)

    _force_triton(monkeypatch)
    expected_state = inp.ssm_state.clone()
    expected = _run_update(inp, expected_state, is_kda=is_kda)

    calls = _force_cuda(monkeypatch, pla_module, record_calls=True)
    calls.k_last.side_effect = RuntimeError("No kernel instantiation for BV=16")
    state = inp.ssm_state.clone()
    out = _run_update(inp, state, is_kda=is_kda)

    calls.k_last.assert_called_once()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)


def test_pla_miss_mixed_batch_uses_decode_prefix(monkeypatch):
    pla_module = _requires_ppu_pla()
    inp = _make_decode_inputs(2, num_slots=4, seed=19)
    # Qwen passes block_table[:, 0] for the whole batch, but only the
    # first two rows have decode tokens. The last slot belongs to prefill.
    table = torch.tensor([[2, 0], [1, 0], [3, 0]], dtype=torch.int32, device=DEVICE)
    _force_triton(monkeypatch)
    expected_state = inp.ssm_state.clone()
    expected = _run_update(inp, expected_state, ssm_state_indices=table[:2, 0])

    calls = _force_cuda(monkeypatch, pla_module, record_calls=True)
    calls.k_last.side_effect = RuntimeError("No kernel instantiation for BV=16")
    state = inp.ssm_state.clone()
    out = _run_update(inp, state, ssm_state_indices=table[:, 0])

    calls.k_last.assert_called_once()
    torch.testing.assert_close(calls.k_last.call_args.args[10], table[:2, 0])
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)
    torch.testing.assert_close(state[3], inp.ssm_state[3], atol=0, rtol=0)


def test_pla_miss_qwen_warmup_preserves_null_slot(monkeypatch):
    pla_module = _requires_ppu_pla()
    inp = _make_decode_inputs(1, seed=20)
    state = inp.ssm_state[:1].flatten(1).clone()
    indices = torch.zeros((1, 1), dtype=torch.int32, device=DEVICE)
    calls = _force_cuda(monkeypatch, pla_module, record_calls=True)
    calls.k_last.side_effect = RuntimeError("No kernel instantiation for BV=16")
    out = _run_update(
        inp,
        state,
        a=inp.a.unsqueeze(0),
        b=inp.b.unsqueeze(0),
        ssm_state_indices=indices,
    )

    calls.k_last.assert_called_once()
    assert calls.k_last.call_args.args[10] is indices
    assert out.shape == inp.v.shape  # The kernel skips the null slot.
    torch.testing.assert_close(state, inp.ssm_state[:1].flatten(1), atol=0, rtol=0)


def test_pla_miss_multi_token_kda_preserves_state(monkeypatch):
    pla_module = _requires_ppu_pla()
    inp = _make_decode_inputs(1, query_lens=[2], seed=18)
    inp.a = torch.randn(2, HV, K, device=DEVICE, dtype=inp.q.dtype)
    inp.dt_bias = torch.randn(HV, K, device=DEVICE, dtype=torch.float32)
    indices = inp.ssm_state_indices[:, None].repeat(1, 2)
    calls = _force_cuda(monkeypatch, pla_module, record_calls=True)
    error = RuntimeError("No kernel instantiation for BV=16")
    calls.k_last.side_effect = error
    state = inp.ssm_state.clone()
    with pytest.raises(RuntimeError) as caught:
        _run_update(inp, state, is_kda=True, ssm_state_indices=indices)
    assert caught.value is error
    torch.testing.assert_close(state, inp.ssm_state, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# fallback gating: CUDA-eligible handles present, but the call must fall
# back to Triton -> results must be bitwise-identical to the Triton path
# ---------------------------------------------------------------------------
def test_update_falls_back_for_bf16_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    pla_module = _requires_ppu_pla()
    # The CUDA k_last kernel requires a float32 ssm state pool; a bf16 pool
    # must route back to Triton.
    inp = _make_decode_inputs(4, state_dtype=torch.bfloat16, seed=11)

    _force_triton(monkeypatch)
    state_t = inp.ssm_state.clone()
    out_t = _run_update(inp, state_t)

    calls = _force_cuda(monkeypatch, pla_module, record_calls=True)
    state_c = inp.ssm_state.clone()
    out_c = _run_update(inp, state_c)

    calls.k_last.assert_not_called()
    calls.k_last_packed.assert_not_called()
    torch.testing.assert_close(out_c, out_t, atol=0, rtol=0)
    torch.testing.assert_close(state_c, state_t, atol=0, rtol=0)


@pytest.mark.parametrize("accepted_dtype", [torch.int32, torch.int64])
def test_update_spec_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch, accepted_dtype: torch.dtype
) -> None:
    pla_module = _requires_ppu_pla()
    batch, num_spec = 3, 2
    inp = _make_decode_inputs(
        batch,
        state_dtype=torch.float32,
        num_slots=batch * num_spec + 1,
        query_lens=[num_spec] * batch,
        seed=12,
    )
    # PLA supports 2D int32 slot tables and int32 accepted tokens.
    # int64 accepted tokens must still fall back; verify dispatch through
    # recorded calls, not by inferring it from numerical equality.
    idx2d = (
        (torch.randperm(batch * num_spec).reshape(batch, num_spec) + 1)
        .to(torch.int32)
        .to(DEVICE)
    )
    num_accepted = torch.tensor([1, 2, 1], dtype=accepted_dtype, device=DEVICE)

    _force_triton(monkeypatch)
    state_t = inp.ssm_state.clone()
    out_t = _run_update(
        inp, state_t, ssm_state_indices=idx2d, num_accepted_tokens=num_accepted
    )

    calls = _force_cuda(monkeypatch, pla_module, record_calls=True)
    state_c = inp.ssm_state.clone()
    out_c = _run_update(
        inp, state_c, ssm_state_indices=idx2d, num_accepted_tokens=num_accepted
    )

    calls.k_last_packed.assert_not_called()
    if accepted_dtype == torch.int32:
        calls.k_last.assert_called_once()
        args = calls.k_last.call_args.args
        assert args[10] is idx2d
        assert args[15] is True  # Per-token speculative writeback only.
        assert args[18] is num_accepted
        assert args[-1] is False
        # Use existing cross-backend tolerances, not same-path bitwise equality.
        _assert_parity(out_c, out_t, state_c, state_t)
    else:
        calls.k_last.assert_not_called()
        torch.testing.assert_close(out_c, out_t, atol=0, rtol=0)
        torch.testing.assert_close(state_c, state_t, atol=0, rtol=0)
    torch.testing.assert_close(state_c[0], inp.ssm_state[0], atol=0, rtol=0)
    torch.testing.assert_close(state_t[0], inp.ssm_state[0], atol=0, rtol=0)


def test_update_falls_back_for_non_128_head_dim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pla_module = _requires_ppu_pla()
    # The CUDA kernel hard-codes K == V == 128; other head dims must fall back.
    inp = _make_decode_inputs(4, state_dtype=torch.float32, head_dim=64, seed=13)

    _force_triton(monkeypatch)
    state_t = inp.ssm_state.clone()
    out_t = _run_update(inp, state_t)

    calls = _force_cuda(monkeypatch, pla_module, record_calls=True)
    state_c = inp.ssm_state.clone()
    out_c = _run_update(inp, state_c)

    calls.k_last.assert_not_called()
    calls.k_last_packed.assert_not_called()
    torch.testing.assert_close(out_c, out_t, atol=0, rtol=0)
    torch.testing.assert_close(state_c, state_t, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# boundary conditions
# ---------------------------------------------------------------------------
def test_packed_null_state_idx_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never write back to vLLM's NULL_BLOCK_ID=0; padding must not affect real requests."""
    pla_module = _requires_ppu_pla()
    batch = 4
    inp = _make_decode_inputs(batch, state_dtype=torch.float32, num_slots=8, seed=14)
    padded_idx = inp.ssm_state_indices.clone()
    padded_idx[1] = 0  # NULL_BLOCK_ID: padded request under CUDA graphs

    calls = _force_cuda(monkeypatch, pla_module, record_calls=True)
    state_pad = inp.ssm_state.clone()
    inp_padded = SimpleNamespace(**{**vars(inp), "ssm_state_indices": padded_idx})
    out_pad = _run_packed(inp_padded, state_pad)

    # Reference: the same batch without the padded request.
    keep = [0, 2, 3]
    inp_ref = SimpleNamespace(
        **{
            **vars(inp),
            "mixed_qkv": inp.mixed_qkv[keep].contiguous(),
            "a": inp.a[keep].contiguous(),
            "b": inp.b[keep].contiguous(),
            "ssm_state_indices": inp.ssm_state_indices[keep].clone(),
            "cu_seqlens": torch.arange(len(keep) + 1, dtype=torch.int32, device=DEVICE),
        }
    )
    state_ref = inp.ssm_state.clone()
    out_ref = _run_packed(inp_ref, state_ref)

    # Real requests: bitwise-identical outputs and state updates (same CUDA
    # kernel, deterministic per (request, head) program).
    torch.testing.assert_close(out_pad[keep], out_ref, atol=0, rtol=0)
    used_slots = inp.ssm_state_indices[keep].long()
    torch.testing.assert_close(
        state_pad[used_slots], state_ref[used_slots], atol=0, rtol=0
    )
    assert calls.k_last_packed.call_count == 2
    calls.k_last.assert_not_called()
    assert all(call.args[-1] is False for call in calls.k_last_packed.call_args_list)
    # The null slot, original slot replaced by padding, and all other unused
    # slots must remain bitwise unchanged.
    untouched = torch.ones(inp.ssm_state.shape[0], dtype=torch.bool, device=DEVICE)
    untouched[used_slots] = False
    torch.testing.assert_close(
        state_pad[untouched], inp.ssm_state[untouched], atol=0, rtol=0
    )


# ---------------------------------------------------------------------------
# performance benchmarks (recorded, not asserted)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("batch", [32, 128])
def test_packed_decode_perf(monkeypatch: pytest.MonkeyPatch, batch: int) -> None:
    pla_module = _requires_ppu_pla()
    inp = _make_decode_inputs(batch, state_dtype=torch.float32, seed=21)

    _force_triton(monkeypatch)
    state = inp.ssm_state.clone()
    t_ms, t_mem = _bench(lambda: _run_packed(inp, state))

    _force_cuda(monkeypatch, pla_module)
    state = inp.ssm_state.clone()
    c_ms, c_mem = _bench(lambda: _run_packed(inp, state))

    print(
        f"\n[packed_decode perf] batch={batch}: "
        f"triton {t_ms:.3f} ms / {t_mem:.1f} MiB  vs  "
        f"cuda {c_ms:.3f} ms / {c_mem:.1f} MiB  "
        f"(speedup {t_ms / c_ms:.2f}x)"
    )


@pytest.mark.parametrize("batch", [32, 128])
def test_update_perf(monkeypatch: pytest.MonkeyPatch, batch: int) -> None:
    pla_module = _requires_ppu_pla()
    inp = _make_decode_inputs(batch, state_dtype=torch.float32, seed=22)

    _force_triton(monkeypatch)
    state = inp.ssm_state.clone()
    t_ms, t_mem = _bench(lambda: _run_update(inp, state))

    _force_cuda(monkeypatch, pla_module)
    state = inp.ssm_state.clone()
    c_ms, c_mem = _bench(lambda: _run_update(inp, state))

    print(
        f"\n[update perf] batch={batch}: "
        f"triton {t_ms:.3f} ms / {t_mem:.1f} MiB  vs  "
        f"cuda {c_ms:.3f} ms / {c_mem:.1f} MiB  "
        f"(speedup {t_ms / c_ms:.2f}x)"
    )
