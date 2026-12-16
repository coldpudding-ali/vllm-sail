# SPDX-License-Identifier: Apache-2.0
"""Device numerical and torch.compile checks for native PPU Multi-LoRA Punica."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("requires a real PPU/CUDA device", allow_module_level=True)

from vllm_sail import _custom_ops as sail_ops  # noqa: E402

pytestmark = [pytest.mark.ppu]


@pytest.fixture(scope="module")
def ppu_lora_ops():
    if not sail_ops.ensure_lora_ops_initialized():
        pytest.skip("vllm_sail._C Multi-LoRA ops are not built in this environment")
    return sail_ops


def _build_segment_meta(
    token_lora_ids: torch.Tensor,
    *,
    pad_tokens: int = 0,
    idx_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct V1 LoRAKernelMeta-style segment tensors with optional padding."""
    device = token_lora_ids.device
    ids_cpu = token_lora_ids.cpu().tolist()
    m_total = len(ids_cpu)

    groups: dict[int, list[int]] = {}
    for tok_idx, lid in enumerate(ids_cpu):
        groups.setdefault(int(lid), []).append(tok_idx)

    active_ids = sorted(k for k in groups if k >= 0)
    sorted_indices: list[int] = []
    seg_indptr: list[int] = []
    seg_lens: list[int] = []
    lora_indices: list[int] = []

    cursor = 0
    for lid in active_ids:
        toks = groups[lid]
        seg_indptr.append(cursor)
        seg_lens.append(len(toks))
        lora_indices.append(lid)
        sorted_indices.extend(toks)
        cursor += len(toks)

    # Append inactive (-1) and stale padding slots beyond active segments to
    # emulate V1 CUDA-graph padded metadata.
    if -1 in groups:
        seg_indptr.append(cursor)
        seg_lens.append(len(groups[-1]))
        lora_indices.append(-1)
        sorted_indices.extend(groups[-1])
        cursor += len(groups[-1])

    while len(sorted_indices) < m_total + pad_tokens:
        # Deliberately point stale padding entries at token 0 so any bug that
        # touches inactive/padding segments immediately corrupts row 0.
        sorted_indices.append(0)

    if pad_tokens > 0:
        seg_indptr.append(cursor)
        seg_lens.append(pad_tokens)
        lora_indices.append(-1)

    no_lora = len(active_ids) == 0
    return (
        torch.tensor(seg_indptr, dtype=idx_dtype, device=device),
        torch.tensor(seg_lens, dtype=idx_dtype, device=device),
        torch.tensor(lora_indices, dtype=idx_dtype, device=device),
        torch.tensor(sorted_indices, dtype=idx_dtype, device=device),
        torch.tensor([no_lora], dtype=torch.bool, device="cpu"),
    )


def _ref_shrink(
    x: torch.Tensor,
    lora_a_list: list[torch.Tensor],
    y_init_list: list[torch.Tensor],
    lora_indices: torch.Tensor,
    scale: float,
    add_inputs: bool,
) -> list[torch.Tensor]:
    outs = []
    ids = lora_indices.cpu().tolist()
    for a, y0 in zip(lora_a_list, y_init_list, strict=True):
        a3 = a.squeeze(1) if a.dim() == 4 else a
        ref = y0.clone() if add_inputs else torch.zeros_like(y0)
        for t, lid in enumerate(ids):
            if 0 <= lid < a3.size(0):
                acc = scale * (x[t].float() @ a3[lid].float().T)
                if add_inputs:
                    acc = acc + y0[t].float()
                ref[t] = acc.to(y0.dtype)
        outs.append(ref)
    return outs


def _ref_expand(
    x_list: list[torch.Tensor],
    lora_b_list: list[torch.Tensor],
    y_init: torch.Tensor,
    lora_indices: torch.Tensor,
    offsets: list[int],
    sizes: list[int],
    scale: float,
    add_inputs: bool,
    cast_acc_before_add: bool,
) -> torch.Tensor:
    ref = y_init.clone()
    ids = lora_indices.cpu().tolist()
    for s, (xs, b) in enumerate(zip(x_list, lora_b_list, strict=True)):
        b3 = b.squeeze(1) if b.dim() == 4 else b
        off, sz = offsets[s], sizes[s]
        for t, lid in enumerate(ids):
            if 0 <= lid < b3.size(0):
                acc = scale * (xs[t].float() @ b3[lid].float().T)
                if cast_acc_before_add:
                    acc_cast = acc.to(y_init.dtype)
                    if add_inputs:
                        ref[t, off : off + sz] = (
                            y_init[t, off : off + sz].float() + acc_cast.float()
                        ).to(y_init.dtype)
                    else:
                        ref[t, off : off + sz] = acc_cast
                else:
                    if add_inputs:
                        acc = acc + y_init[t, off : off + sz].float()
                    ref[t, off : off + sz] = acc.to(y_init.dtype)
    return ref


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["bgmv", "sgmv"])
def test_multislice_asymmetric_shrink_and_expand_parity(ppu_lora_ops, dtype, mode):
    torch.manual_seed(42)
    device = torch.device("cuda")
    m, h, r, num_loras = 37, 256, 16, 4
    slice_sizes = [128, 64, 64]
    offsets = [0, 128, 192]
    h_out = sum(slice_sizes) + 16  # trailing untouched columns

    x = torch.randn((m, h), dtype=dtype, device=device) * 0.25
    lora_a = [
        torch.randn((num_loras, 1, r, h), dtype=dtype, device=device) * 0.25
        for _ in range(3)
    ]
    lora_b = [
        torch.randn((num_loras, 1, sz, r), dtype=dtype, device=device) * 0.25
        for sz in slice_sizes
    ]
    # Mix active LoRA IDs and base-only (-1) tokens across the batch.
    token_lora_ids = torch.tensor(
        [0, -1, 2, 1, 3, -1, 0, 2, -1] * 4 + [1], dtype=torch.int32, device=device
    )
    assert token_lora_ids.numel() == m

    sentinel_shrink = [
        torch.full((m, r), 123.0, dtype=torch.float32, device=device) for _ in range(3)
    ]
    y_shrink = [t.clone() for t in sentinel_shrink]
    scale = 0.5

    if mode == "bgmv":
        no_lora = torch.tensor([False], dtype=torch.bool, device="cpu")
        ppu_lora_ops.ppu_bgmv_shrink(
            x, lora_a, y_shrink, token_lora_ids, no_lora, scale, add_inputs=False
        )
    else:
        seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
            token_lora_ids, pad_tokens=8
        )
        ppu_lora_ops.ppu_sgmv_shrink(
            x,
            lora_a,
            y_shrink,
            seg_indptr,
            seg_lens,
            seg_loras,
            tok_sorted,
            no_lora,
            scale,
            add_inputs=False,
        )

    ref_shrink = _ref_shrink(
        x, lora_a, sentinel_shrink, token_lora_ids, scale, add_inputs=False
    )
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    base_mask = token_lora_ids == -1
    for ys, rs in zip(y_shrink, ref_shrink, strict=True):
        torch.testing.assert_close(ys, rs, rtol=tol, atol=tol)
        # Base-only (-1) rows must be exact zeros when add_inputs=False.
        assert torch.equal(ys[base_mask], torch.zeros_like(ys[base_mask]))

    # Expand with residual preservation on -1 rows and trailing untouched cols.
    y_init = torch.randn((m, h_out), dtype=dtype, device=device) * 0.5
    y_out = y_init.clone()
    x_exp = [ys.to(dtype) for ys in y_shrink]

    if mode == "bgmv":
        ppu_lora_ops.ppu_bgmv_expand_slice(
            x_exp,
            lora_b,
            y_out,
            token_lora_ids,
            no_lora,
            offsets,
            slice_sizes,
            1.0,
            add_inputs=True,
            cast_acc_before_add=True,
        )
    else:
        ppu_lora_ops.ppu_sgmv_expand_slice(
            x_exp,
            lora_b,
            y_out,
            seg_indptr,
            seg_lens,
            seg_loras,
            tok_sorted,
            no_lora,
            offsets,
            slice_sizes,
            1.0,
            add_inputs=True,
            cast_acc_before_add=True,
        )

    ref_out = _ref_expand(
        x_exp,
        lora_b,
        y_init,
        token_lora_ids,
        offsets,
        slice_sizes,
        1.0,
        add_inputs=True,
        cast_acc_before_add=True,
    )
    torch.testing.assert_close(y_out, ref_out, rtol=tol, atol=tol)
    # Bit-exact preservation for base-only (-1) rows and out-of-slice columns.
    assert torch.equal(y_out[base_mask], y_init[base_mask])
    assert torch.equal(y_out[:, sum(slice_sizes) :], y_init[:, sum(slice_sizes) :])


def test_sgmv_active_segment_padding_and_no_lora_fast_exit(ppu_lora_ops):
    device = torch.device("cuda")
    m, h, r = 16, 64, 8
    x = torch.randn((m, h), dtype=torch.bfloat16, device=device)
    lora_a = [torch.randn((2, r, h), dtype=torch.bfloat16, device=device)]
    lora_b = [torch.randn((2, h, r), dtype=torch.bfloat16, device=device)]

    # All-inactive (-1) batch: no_lora_flag_cpu=True must exit cleanly without
    # modifying y_shrink or y_expand.
    all_base = torch.full((m,), -1, dtype=torch.int32, device=device)
    seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
        all_base, pad_tokens=4
    )
    assert bool(no_lora.item()) is True

    y_shrink_init = torch.full((m, r), 7.5, dtype=torch.float32, device=device)
    y_shrink = y_shrink_init.clone()
    ppu_lora_ops.ppu_sgmv_shrink(
        x,
        lora_a,
        [y_shrink],
        seg_indptr,
        seg_lens,
        seg_loras,
        tok_sorted,
        no_lora,
        1.0,
        add_inputs=False,
    )
    assert torch.equal(y_shrink, y_shrink_init)

    y_exp_init = torch.randn((m, h), dtype=torch.bfloat16, device=device)
    y_exp = y_exp_init.clone()
    ppu_lora_ops.ppu_sgmv_expand_slice(
        [y_shrink.to(torch.bfloat16)],
        lora_b,
        y_exp,
        seg_indptr,
        seg_lens,
        seg_loras,
        tok_sorted,
        no_lora,
        [0],
        [h],
        1.0,
        add_inputs=True,
        cast_acc_before_add=True,
    )
    assert torch.equal(y_exp, y_exp_init)


def test_sgmv_expand_fp32_cancellation_exact(ppu_lora_ops):
    """Verify FP32 inner-product accumulation avoids half-precision cancellation."""
    device = torch.device("cuda")
    m, r, n = 20, 16, 32
    x = torch.zeros((m, r), dtype=torch.bfloat16, device=device)
    x[:, 0] = 4096.0
    x[:, 1] = -4096.0
    x[:, 2] = 1.0

    w = torch.zeros((1, n, r), dtype=torch.bfloat16, device=device)
    w[0, :, 0] = 1.0
    w[0, :, 1] = 1.0
    w[0, :, 2] = 1.0

    y = torch.zeros((m, n), dtype=torch.bfloat16, device=device)
    token_lora_ids = torch.zeros((m,), dtype=torch.int32, device=device)
    seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
        token_lora_ids
    )
    ppu_lora_ops.ppu_sgmv_expand_slice(
        [x],
        [w],
        y,
        seg_indptr,
        seg_lens,
        seg_loras,
        tok_sorted,
        no_lora,
        [0],
        [n],
        1.0,
        add_inputs=False,
        cast_acc_before_add=True,
    )
    assert torch.equal(y, torch.ones_like(y))


def test_sgmv_int64_overflow_segment_bounds_safe(ppu_lora_ops):
    """Overflowing int64 seg_lens must clamp cleanly to M_total without OOB."""
    device = torch.device("cuda")
    m, h, r = 8, 64, 8
    x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25
    lora_a = [torch.randn((2, r, h), dtype=torch.bfloat16, device=device) * 0.25]
    y = torch.zeros((m, r), dtype=torch.float32, device=device)

    seg_indptr = torch.tensor([2], dtype=torch.int64, device=device)
    seg_lens = torch.tensor([(1 << 63) - 1], dtype=torch.int64, device=device)
    seg_loras = torch.tensor([0], dtype=torch.int64, device=device)
    tok_sorted = torch.arange(m, dtype=torch.int64, device=device)
    no_lora = torch.tensor([False], dtype=torch.bool, device="cpu")

    ppu_lora_ops.ppu_sgmv_shrink(
        x,
        lora_a,
        [y],
        seg_indptr,
        seg_lens,
        seg_loras,
        tok_sorted,
        no_lora,
        1.0,
        add_inputs=False,
    )
    torch.cuda.synchronize()
    # Rows 0..1 were outside [seg_start=2, M=8) so they remain zero; rows 2..7
    # match the FP32 reference for adapter 0.
    assert torch.equal(y[:2], torch.zeros_like(y[:2]))
    expected = x[2:].float() @ lora_a[0][0].float().T
    torch.testing.assert_close(y[2:], expected, rtol=2e-2, atol=2e-2)


def test_bgmv_shrink_rejects_overlapping_outputs(ppu_lora_ops):
    """Aliased output slices must be rejected before launching the shrink kernel."""
    device = torch.device("cuda")
    m, h, r = 8, 64, 8
    x = torch.randn((m, h), dtype=torch.bfloat16, device=device)
    lora_a = [
        torch.randn((2, r, h), dtype=torch.bfloat16, device=device),
        torch.randn((2, r, h), dtype=torch.bfloat16, device=device),
    ]
    shared = torch.zeros((m, r), dtype=torch.float32, device=device)
    lora_indices = torch.zeros((m,), dtype=torch.int32, device=device)
    no_lora = torch.tensor([False], dtype=torch.bool, device="cpu")

    with pytest.raises(RuntimeError, match="overlapping|aliased"):
        ppu_lora_ops.ppu_bgmv_shrink(
            x,
            lora_a,
            [shared, shared],
            lora_indices,
            no_lora,
            1.0,
            add_inputs=False,
        )


@pytest.mark.parametrize("is_prefill", [False, True])
def test_torch_compile_fullgraph_zero_breaks(ppu_lora_ops, is_prefill):
    """Both decode (BGMV) and prefill/V1 (SGMV) paths must trace fullgraph=True."""
    device = torch.device("cuda")
    m, h, r, num_loras = 16, 128, 8, 2
    slice_sizes = [64, 64]
    offsets = [0, 64]

    x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25
    lora_a = [
        torch.randn((num_loras, 1, r, h), dtype=torch.bfloat16, device=device) * 0.25
        for _ in range(2)
    ]
    lora_b = [
        torch.randn((num_loras, 1, sz, r), dtype=torch.bfloat16, device=device) * 0.25
        for sz in slice_sizes
    ]
    y_init = torch.randn((m, sum(slice_sizes)), dtype=torch.bfloat16, device=device)
    token_lora_ids = torch.tensor([0, 1, -1, 0] * 4, dtype=torch.int32, device=device)
    seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
        token_lora_ids, pad_tokens=4
    )

    def run_lora(inp: torch.Tensor, base_y: torch.Tensor) -> torch.Tensor:
        out = base_y.clone()
        buf = torch.empty((2, inp.size(0), r), dtype=torch.float32, device=inp.device)
        y_list = [buf[0], buf[1]]
        if not is_prefill:
            ppu_lora_ops.ppu_bgmv_shrink(
                inp, lora_a, y_list, token_lora_ids, no_lora, 0.5, add_inputs=False
            )
            x_cast = buf.to(out.dtype)
            ppu_lora_ops.ppu_bgmv_expand_slice(
                [x_cast[0], x_cast[1]],
                lora_b,
                out,
                token_lora_ids,
                no_lora,
                offsets,
                slice_sizes,
                1.0,
                add_inputs=True,
                cast_acc_before_add=True,
            )
        else:
            ppu_lora_ops.ppu_sgmv_shrink(
                inp,
                lora_a,
                y_list,
                seg_indptr,
                seg_lens,
                seg_loras,
                tok_sorted,
                no_lora,
                0.5,
                add_inputs=False,
            )
            x_cast = buf.to(out.dtype)
            ppu_lora_ops.ppu_sgmv_expand_slice(
                [x_cast[0], x_cast[1]],
                lora_b,
                out,
                seg_indptr,
                seg_lens,
                seg_loras,
                tok_sorted,
                no_lora,
                offsets,
                slice_sizes,
                1.0,
                add_inputs=True,
                cast_acc_before_add=True,
            )
        return out

    eager_out = run_lora(x, y_init)
    compiled_fn = torch.compile(run_lora, fullgraph=True, backend="eager")
    compiled_out = compiled_fn(x, y_init)
    torch.testing.assert_close(compiled_out, eager_out, rtol=1e-3, atol=1e-3)


def test_punica_wrapper_ppu_e2e_and_compile(ppu_lora_ops):
    """Exercise PunicaWrapperPPU directly (eager + torch.compile fullgraph)."""
    pytest.importorskip("vllm")
    from vllm_sail.lora.punica_ppu import PunicaWrapperPPU

    device = torch.device("cuda")
    m, h, r, num_loras = 12, 128, 8, 2
    slice_sizes = (64, 32, 32)
    h_out = sum(slice_sizes)

    x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25
    lora_a = tuple(
        torch.randn((num_loras, 1, r, h), dtype=torch.bfloat16, device=device) * 0.25
        for _ in range(3)
    )
    lora_b = tuple(
        torch.randn((num_loras, 1, sz, r), dtype=torch.bfloat16, device=device) * 0.25
        for sz in slice_sizes
    )
    token_lora_ids = torch.tensor(
        [0, -1, 1, 0, 1, -1] * 2, dtype=torch.int32, device=device
    )
    seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
        token_lora_ids, pad_tokens=4
    )
    seg_start_loc = torch.cat(
        [seg_indptr, torch.tensor([m], dtype=torch.int32, device=device)]
    )

    wrapper = object.__new__(PunicaWrapperPPU)
    wrapper._token_lora_indices = token_lora_ids
    wrapper.indices_len = [m, m, m, m]
    wrapper.token_mapping_meta = types.SimpleNamespace(
        lora_token_start_loc=seg_start_loc,
        num_tokens_per_lora=seg_lens,
        active_lora_ids=seg_loras,
        token_indices_sorted_by_lora_ids=tok_sorted,
        no_lora_flag_cpu=no_lora,
    )

    y_init = torch.randn((m, h_out), dtype=torch.bfloat16, device=device) * 0.5
    ref_shrink = _ref_shrink(
        x,
        list(lora_a),
        [torch.zeros((m, r), dtype=torch.float32, device=device) for _ in range(3)],
        token_lora_ids,
        0.5,
        add_inputs=False,
    )
    ref_out = _ref_expand(
        [t.to(torch.bfloat16) for t in ref_shrink],
        list(lora_b),
        y_init,
        token_lora_ids,
        [0, 64, 96],
        list(slice_sizes),
        1.0,
        add_inputs=True,
        cast_acc_before_add=True,
    )

    for is_prefill in (False, True):
        wrapper.is_prefill = is_prefill

        def forward(inp: torch.Tensor, base_y: torch.Tensor) -> torch.Tensor:
            out = base_y.clone()
            wrapper.add_lora_linear(out, inp, lora_a, lora_b, 0.5, slice_sizes)
            return out

        eager = forward(x, y_init)
        torch.testing.assert_close(eager, ref_out, rtol=2e-2, atol=2e-2)
        compiled = torch.compile(forward, fullgraph=True, backend="eager")(x, y_init)
        torch.testing.assert_close(compiled, eager, rtol=1e-3, atol=1e-3)
