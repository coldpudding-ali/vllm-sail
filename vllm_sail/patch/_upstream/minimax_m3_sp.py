# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# vllm/models/minimax_m3/nvidia/model.py @ 974bded893a932e06b62e25f64b61b079d642c52
# ruff: noqa: F821

from __future__ import annotations


class MiniMaxM3DecoderLayer:
    def forward_after_input_norm(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | QuantizedActivation,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor | MoEOutput, torch.Tensor]:
        if self.use_sequence_parallel:
            # PPU MODIFICATION: begin
            from vllm_sail import envs as sail_envs
            from vllm_sail.model_executor.layers.sequence_parallel import (
                gather_for_linear,
            )

            hidden_states = gather_for_linear(
                hidden_states,
                positions.shape[0],
                self.self_attn.qkv_proj,
                sail_envs.VLLM_SAIL_SP_ALL_GATHER_FP8_MIN_TOKENS,
            )
            # PPU MODIFICATION: end
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        if self.use_sequence_parallel:
            # Attention already reduce-scattered its output to this rank's shard.
            hidden_states, residual = self.post_attention_layernorm(
                hidden_states, residual
            )
        else:
            hidden_states, residual = fused_allreduce_gemma_rms_norm(
                hidden_states, residual, self.post_attention_layernorm
            )
        if self.is_moe_layer and self.block_sparse_moe.defers_finalize(
            hidden_states.shape[0]
        ):
            # The next layer's input norm finalizes it with the all-reduce.
            return self.block_sparse_moe.forward_unfinalized(hidden_states), residual
        ffn = self.block_sparse_moe if self.is_moe_layer else self.mlp
        hidden_states = ffn(hidden_states)
        return hidden_states, residual
