#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: bash scripts/run_dsv41_fp4_direct.sh vllm serve MODEL [arguments...]
set -Eeuo pipefail
if (( $# == 0 )); then
    echo "Usage: $0 COMMAND [ARGUMENTS...]" >&2
    exit 2
fi
export VLLM_SAIL_FUSED_NORM_ROPE_ATTN=1
export VLLM_SAIL_PPU_KV_MXFP8=1
export VLLM_SAIL_PPU_KV_NVFP4=1
export VLLM_SAIL_FUSED_ATTN_PER_TOKEN_SCALE=1
export VLLM_SAIL_FUSED_ATTN_FP4_DIRECT=1
export VLLM_SAIL_FUSED_ATTN_METADATA_CACHE="${VLLM_SAIL_FUSED_ATTN_METADATA_CACHE:-1}"
exec "$@"
