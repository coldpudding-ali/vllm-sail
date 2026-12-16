# SPDX-License-Identifier: Apache-2.0
"""Enable the upstream Triton gated SWA decode kernel on PPU.

Upstream gates ``fuse_swa_gate`` on device capability 103 and FA version 2.
The kernel itself is portable Triton; M890 fails only those two gates (it
selects FA version 3, whose dispatched kernels are the same sm80-style
cutlass family, and head 192 / BF16 hold). Per-batch fallbacks inside
``forward_with_headwise_gate`` still cover prefill and non-uniform batches.
The fallback gate is also rewritten in place so its follow-up ``copy_`` into
the same output buffer becomes a no-op (prefill otherwise pays one extra
allocation + DtoD per layer).
"""

from vllm_sail import envs

_installed = False


def install() -> None:
    global _installed
    if _installed:
        return

    from vllm.platforms import current_platform

    if not current_platform.is_ppu() or not envs.VLLM_SAIL_STEP5_FUSED_SWA_DECODE:
        return

    import functools

    import torch
    from vllm.models.step5.nvidia import model

    from vllm_sail.patch.utils import patch

    original_init = model.Step5Attention.__init__

    @patch(
        model.__name__,
        "Step5Attention.__init__",
        reason="Run the upstream Triton gated SWA decode kernel on M890.",
        remove_when="Upstream enables fuse_swa_gate beyond device capability 103.",
    )
    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # PPU MODIFICATION: begin — M890 fails only the capability-103 and
        # FA-version-2 gates; head 192 and the paged KV layout still hold.
        impl = self.attn.impl
        if (
            not self.fuse_swa_gate
            and not self.use_dsa_backend
            and self.use_head_wise_attn_gate
            and self.params_dtype == torch.bfloat16
            and impl.head_size == 192
            and impl.vllm_flash_attn_version in (2, 3)
        ):
            self.fuse_swa_gate = True
        # PPU MODIFICATION: end

    from vllm.models.step5.nvidia import sparse_attention
    from vllm.models.step5.nvidia.ops import attention_gate, swa_decode
    from vllm.triton_utils import triton

    original_swa = swa_decode.swa_decode_gated

    @patch(
        swa_decode.__name__,
        "swa_decode_gated",
        reason="Use a 256-token KV tile for PPU M890 Step5 MTP verification.",
        remove_when="Upstream tunes the PPU Step5 MTP SWA shape.",
    )
    @functools.wraps(original_swa)
    def swa_decode_gated(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        gate,
        output,
        *,
        scale,
        window,
        query_len,
        splits,
        pack=1,
    ):
        if (
            query_len == 4
            and window == 512
            and splits == pack == 1
            and query.shape == (64, 16, 192)
            # PPU MODIFICATION: begin
            and query.shape[0] == seq_lens.shape[0] * query_len
            # PPU MODIFICATION: end
            and key_cache.shape[1:] == value_cache.shape[1:] == (64, 1, 192)
            and query.dtype
            == key_cache.dtype
            == value_cache.dtype
            == output.dtype
            == torch.bfloat16
            and query.stride(-1)
            == key_cache.stride(-1)
            == value_cache.stride(-1)
            == output.stride(-1)
            == 1
            and block_table.stride(-1) == 1
            and current_platform.has_device_capability(89)
        ):
            from vllm_sail.models.step5.ops.swa_decode import run_mtp_swa

            return run_mtp_swa(
                query,
                key_cache,
                value_cache,
                block_table,
                seq_lens,
                gate,
                output,
                scale,
            )
        return original_swa(
            query,
            key_cache,
            value_cache,
            block_table,
            seq_lens,
            gate,
            output,
            scale=scale,
            window=window,
            query_len=query_len,
            splits=splits,
            pack=pack,
        )

    original_gate = attention_gate.headwise_sigmoid_gate

    @patch(
        sparse_attention.__name__,
        "headwise_sigmoid_gate",
        reason="Gate the SWA/DSA fallback output in place; the callers' copy_ back into the same buffer becomes a no-op.",
        remove_when="Upstream writes the fallback gate result in place.",
    )
    @functools.wraps(original_gate)
    def headwise_sigmoid_gate(
        attention, gate, active=None, *, slot_mapping=None, out=None
    ):
        # PPU MODIFICATION: begin — alias Output with Attention. Both callers
        # (SWA and DSA fallbacks) copy the result back into this same buffer;
        # torch self-copy_ emits no kernel, so this drops one allocation and
        # one DtoD per layer. Kernel blocks are disjoint and load before
        # store, so the aliasing is numerically exact.
        if active is not None and slot_mapping is not None:
            raise ValueError("Pass either active flags or decode slots")
        if out is not None and (
            out.shape != attention.shape
            or out.dtype != attention.dtype
            or out.device != attention.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "Gate output must be contiguous and match attention shape/dtype/device"
            )
        output = out
        if output is None:
            output = (
                attention
                if attention.is_contiguous()
                else attention.new_empty(attention.shape)
            )
        mask = active if active is not None else slot_mapping
        head_dim = attention.shape[1] // gate.shape[1]
        attention_gate._headwise_sigmoid_gate[
            (attention.shape[0], triton.cdiv(attention.shape[1], 1024))
        ](
            attention,
            gate,
            output,
            mask,
            mask.stride(0) if mask is not None else 0,
            mask is not None,
            slot_mapping is not None,
            mask.numel() if mask is not None else 0,
            attention.shape[1],
            head_dim,
            *attention.stride(),
            *gate.stride(),
            1024,
            enable_fp_fusion=False,
        )
        return output
        # PPU MODIFICATION: end

    _installed = True


install()
