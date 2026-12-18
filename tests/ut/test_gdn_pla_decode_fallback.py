# SPDX-License-Identifier: Apache-2.0
"""Device-free dispatch tests for GDN and KDA after a PLA instantiation miss.

The PLA fast path wraps the external CUDA kernel in ``try/except RuntimeError``.
On a ``"No kernel instantiation"`` miss it may fall back to the in-function
Triton kernel, whose state write-back reads
``ssm_state_indices[i_n * stride_indices_seq + i_t]`` with a *unit* per-token
stride. These tests pin the fallback's shape handling:

* non-spec 1D and single-column tables provide one slot per sequence.
  Only the active rows are broadcast to a contiguous ``(N, T)`` table;
* a genuine multi-column 2D spec table falls back after ``contiguous()``;
* a 2D spec table that cannot cover its tokens (zero token stride, or a single
  column) re-raises instead of reading past itself;
* a KDA sequence that may hold more than one token re-raises, because its
  recurrence cannot be reproduced by the Triton fallback;
* any error that is not an instantiation miss propagates unchanged.
"""

from __future__ import annotations

from itertools import pairwise
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function

NAME = "fused_sigmoid_gating_delta_rule_update"
PATCH = "vllm_sail/patch/enhancement/attention/gdn.py"

MISS = "No kernel instantiation for BV=16 WN=4 SN=4 HV_PER_CTA=1"


class Tensor:
    """Minimal tensor double exposing only what the extracted body touches."""

    def __init__(self, shape, dtype="fp32", ndim=None, strides=None):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.ndim = len(self.shape) if ndim is None else ndim
        self._strides = strides

    def contiguous(self):
        return self

    def new_empty(self, *shape):
        return Tensor(shape, self.dtype)

    def stride(self, dimension=None):
        if self._strides is not None:
            return self._strides if dimension is None else self._strides[dimension]
        if dimension is None:
            return tuple(1 for _ in range(self.ndim))
        return 1

    def squeeze(self, dimension):
        return self

    def __getitem__(self, index):
        if isinstance(index, slice):
            rows = len(range(self.shape[0])[index])
            return Tensor((rows, *self.shape[1:]), self.dtype)
        assert index == (slice(None), None), index
        return Tensor((self.shape[0], 1), self.dtype)

    def expand(self, *shape):
        for current, target in zip(self.shape, shape, strict=True):
            if current not in (1, target):
                raise RuntimeError(f"Cannot expand {self.shape} to {shape}")
        return Tensor(shape, self.dtype)


class Offsets(Tensor):
    def __init__(self, values):
        super().__init__((len(values),), "int32")
        self.values = values

    def __len__(self):
        return len(self.values)

    def diff(self):
        lengths = [end - start for start, end in pairwise(self.values)]
        return NS(amax=lambda: NS(item=lambda: max(lengths)))


def _miss(*args):
    raise RuntimeError(MISS)


def _run(
    modules,
    pla_k_last,
    *,
    tokens=1,
    indices=None,
    num_accepted_tokens=None,
    cu_seqlens=None,
    is_kda=False,
    capturing=False,
):
    """Extract the body with a faked PLA kernel and drive an FP32 decode call.

    The tensor shapes and dtypes satisfy every static gating condition (FP32
    state, int32 indices, ``K == V == 128``), so control always reaches the
    ``cuda_k_last`` call. With offsets, ``T`` is the flattened token count.
    Returns ``(result, state, launches)`` where ``launches`` records every
    Triton kernel launch, so a test can assert whether the fallback ran.
    """
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda **kwargs: launches.append((grid, kwargs))

    modules(
        "vllm_sail.attention.pla_decode",
        get_sail_cuda_pla_k_last=lambda: pla_k_last,
    )
    namespace = {
        "torch": NS(
            float32="fp32",
            int32="int32",
            cuda=NS(is_current_stream_capturing=lambda: capturing),
        ),
        "triton": NS(
            next_power_of_2=lambda value: 1 << (value - 1).bit_length(),
            cdiv=lambda value, divisor: (value + divisor - 1) // divisor,
        ),
        NAME + "_kernel": Kernel(),
    }
    batch = 1
    if cu_seqlens is not None:
        batch = len(cu_seqlens) - 1
        tokens = cu_seqlens.values[-1]
    if indices is None:
        indices = Tensor((batch,), "int32")
    gate_shape = (4, 128) if is_kda else (4,)
    a_log, dt_bias = Tensor((4,)), Tensor(gate_shape)
    a, b = Tensor((tokens, *gate_shape)), Tensor((tokens, 4))
    q = Tensor((1, tokens, 2, 128))
    k = Tensor((1, tokens, 2, 128))
    v = Tensor((1, tokens, 4, 128))
    initial_state = Tensor((tokens + 1, 4, 128, 128), "fp32")
    result = function(PATCH, NAME, namespace)(
        a_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=indices,
        num_accepted_tokens=num_accepted_tokens,
        is_kda=is_kda,
    )
    return result, initial_state, launches


def test_pla_success_returns_without_triton(modules):
    """A satisfied PLA call returns its result without the Triton fallback."""
    sentinel = object()

    result, state, launches = _run(modules, lambda *args: sentinel)
    out, final_state = result
    assert out is sentinel  # PLA fast-path result is returned unchanged
    assert final_state is state
    assert launches == []  # the Triton fallback did not run


def test_other_runtime_error_propagates(modules):
    """A RuntimeError that is not an instantiation miss is re-raised as-is."""

    def pla_k_last(*args):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    with pytest.raises(RuntimeError, match="illegal memory access"):
        _run(modules, pla_k_last)


@pytest.mark.parametrize(
    ("offsets", "tokens", "capturing"),
    [
        (None, 1, False),  # single-token decode
        (None, 2, False),  # one sequence, two tokens
        ([0, 1, 2], 0, True),  # batched decode captured in a cudagraph
        ([0, 0, 2], 0, False),  # an empty row beside a two-token row
        (range(65), 0, False),  # 64-way batched decode
    ],
    ids=["single", "multi-token", "capture", "empty-and-multi", "decode64"],
)
def test_1d_miss_broadcasts_and_falls_back(modules, offsets, tokens, capturing):
    """A complete 1D table is broadcast to a contiguous (N, T) table."""
    cu = Offsets(offsets) if offsets is not None else None
    (_, final_state), state, launches = _run(
        modules, _miss, tokens=tokens, cu_seqlens=cu, capturing=capturing
    )
    assert final_state is state  # inplace_final_state keeps initial_state
    [(_, kwargs)] = launches  # the fallback launched exactly once
    indices = kwargs["ssm_state_indices"]
    assert indices.ndim == 2  # the 1D table was widened
    assert indices.shape == (kwargs["N"], kwargs["T"])  # to a contiguous (N, T)


@pytest.mark.parametrize(
    ("shape", "offsets"),
    [
        ((3,), [0, 1, 2]),  # decode prefix of a mixed decode + prefill batch
        ((1, 1), [0, 1]),  # Qwen startup warmup
        ((3, 1), [0, 2, 3]),  # single-column slots with an unused trailing row
    ],
    ids=["mixed", "warmup", "single-column-varlen"],
)
def test_non_spec_miss_uses_active_rows(modules, shape, offsets):
    n = len(offsets) - 1

    def pla_k_last(*args):
        assert args[10].shape == (n, *shape[1:])
        assert args[18] is None
        raise RuntimeError(MISS)

    (_, final_state), state, launches = _run(
        modules,
        pla_k_last,
        indices=Tensor(shape, "int32"),
        cu_seqlens=Offsets(offsets),
        capturing=True,
    )
    assert final_state is state
    [(_, kwargs)] = launches
    assert kwargs["ssm_state_indices"].shape == (n, offsets[-1])


@pytest.mark.parametrize("shape", [(1,), (1, 1)])
def test_non_spec_miss_does_not_broadcast_across_sequences(modules, shape):
    """A single slot cannot be shared by two active requests."""
    with pytest.raises(RuntimeError, match=MISS):
        _run(
            modules,
            _miss,
            indices=Tensor(shape, "int32"),
            cu_seqlens=Offsets([0, 1, 2]),
        )


@pytest.mark.parametrize(
    "offsets",
    [None, range(17)],
    ids=["single", "decode16"],
)
def test_kda_single_token_falls_back(modules, offsets):
    """KDA falls back when every sequence holds at most one token."""
    cu = Offsets(offsets) if offsets is not None else None
    (_, final_state), state, launches = _run(
        modules, _miss, tokens=1, cu_seqlens=cu, is_kda=True
    )
    assert final_state is state
    [(_, kwargs)] = launches
    assert kwargs["IS_KDA"] is True
    assert kwargs["ssm_state_indices"].ndim == 1  # KDA keeps the 1D table


@pytest.mark.parametrize(
    ("offsets", "capturing"),
    [
        (None, False),  # cu_seqlens unknown -> cannot prove single-token
        ([0, 2, 3], False),  # a sequence carries two tokens
        ([0, 1, 2], True),  # captured: per-sequence counts are off-limits
    ],
    ids=["no-cu", "varlen-multi", "capture"],
)
def test_kda_multi_token_reraises(modules, offsets, capturing):
    """KDA re-raises the original miss when a sequence may hold >1 token."""
    error = RuntimeError(MISS)

    def pla_k_last(*args):
        raise error

    cu = Offsets(offsets) if offsets is not None else None
    with pytest.raises(RuntimeError) as caught:
        _run(
            modules,
            pla_k_last,
            tokens=2,
            cu_seqlens=cu,
            is_kda=True,
            capturing=capturing,
        )
    assert caught.value is error  # the original PLA error, unwrapped


def test_2d_spec_table_falls_back(modules):
    """A genuine multi-column 2D spec table falls back after contiguous()."""
    result, state, launches = _run(
        modules,
        _miss,
        cu_seqlens=Offsets([0, 2]),
        indices=Tensor((1, 2), "int32", ndim=2),
        num_accepted_tokens=Tensor((1,), "int32", ndim=1),
        capturing=True,  # 2D spec has no capture restriction
    )
    out, final_state = result
    assert isinstance(out, Tensor)  # Triton path allocated the output buffer
    assert final_state is state
    assert len(launches) == 1  # spec decode still falls back safely
    assert launches[0][1]["ssm_state_indices"].ndim == 2


@pytest.mark.parametrize(
    "indices",
    [
        Tensor((2, 2), "int32", ndim=2, strides=(1, 0)),  # broadcast view
        Tensor((2, 1), "int32", ndim=2),  # single column
    ],
    ids=["zero-token-stride", "single-column"],
)
def test_2d_unsafe_table_reraises(modules, indices):
    """A 2D table that cannot cover its tokens re-raises the original miss."""
    error = RuntimeError(MISS)

    def pla_k_last(*args):
        raise error

    with pytest.raises(RuntimeError) as caught:
        _run(
            modules,
            pla_k_last,
            cu_seqlens=Offsets([0, 2]),
            indices=indices,
            num_accepted_tokens=Tensor((2,), "int32", ndim=1),
        )
    assert caught.value is error  # re-raised rather than corrupting state
