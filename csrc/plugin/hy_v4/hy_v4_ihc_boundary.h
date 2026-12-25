// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Input/output activation data types supported by ppu_hy_v4_ihc_boundary.
typedef enum {
  PPU_HY_V4_IHC_DTYPE_BF16 = 0,
  PPU_HY_V4_IHC_DTYPE_FP16 = 1,
} ppu_hy_v4_ihc_dtype_t;

// Status codes returned by C ABI entry points.
typedef enum {
  PPU_HY_V4_IHC_OK = 0,
  PPU_HY_V4_IHC_ERR_INVALID_ARG = 1,
  PPU_HY_V4_IHC_ERR_RUNTIME = 2,
  PPU_HY_V4_IHC_ERR_UNSUPPORTED = 3,
} ppu_hy_v4_ihc_status_t;

#define PPU_HY_V4_IHC_HC_MULT 4
#define PPU_HY_V4_IHC_NUM_MIXES (2 * PPU_HY_V4_IHC_HC_MULT)
#define PPU_HY_V4_IHC_NUM_STATS (PPU_HY_V4_IHC_NUM_MIXES + 1)
#define PPU_HY_V4_IHC_MAX_HIDDEN 8192

/**
 * Choose deterministic split-K count for stage-1 statistics reduction.
 * Returns 1 when VLLM_BATCH_INVARIANT=1 so stage-1 uses a fixed reduction tree
 * across all batch sizes.
 * Callers allocate a float32 partials workspace of shape
 * [num_tokens, num_splits, PPU_HY_V4_IHC_NUM_STATS].
 */
int ppu_hy_v4_ihc_choose_splits(int num_tokens, int hidden);

/**
 * Fused HY V4 iHC boundary kernel (pure SAIL HGGC):
 *   1. Optional post step (when x != NULL && post != NULL):
 *        residual_out[t, j, h] = cast<T>(fmaf(post[t, j], x[t, h], residual_in[t, j, h]))
 *      The rounded residual_out feeds subsequent statistics and reduction.
 *   2. Gate projections + RMS statistics over K = 4 * hidden in FP32:
 *        sum_sq[t] = sum_k r_eff[t, k]^2
 *        mix[t, n] = sum_k r_eff[t, k] * weight[n, k]    (n in 0..7)
 *        rstd = rsqrtf(sum_sq[t] / K + rms_eps)
 *        pre[t, j]      = sigmoid(mix[t, j]     * rstd * hc_scale[0] + hc_base[j])     + hc_eps
 *        post_out[t, j] = magnitude * sigmoid(mix[t, 4+j] * rstd * hc_scale[1] + hc_base[4+j]) + post_eps
 *   3. Gated channel reduction + optional round_before_norm + optional RMSNorm:
 *        acc[t, h] = sum_{j=0..3} pre[t, j] * r_eff[t, j, h]
 *        (rounded to T before RMSNorm if round_before_norm != 0)
 *        if norm_weight != NULL:
 *          acc[t, h] = acc[t, h] * rsqrtf(mean_h(acc^2) + variance_eps) * norm_weight[h]
 *        hidden_out[t, h] = cast<T>(acc[t, h])
 *   4. Optional FP8 E4M3FN group-128 quantization (fp8_out_enabled != 0, hidden % 512 == 0):
 *        UE8M0 power-of-2 scales packed into column-major int32 layout
 *        [hidden / 512, scale_stride] (4 scale bytes per int32), matching
 *        per_token_group_quant_fp8_packed_for_deepgemm bitwise.
 *
 * All tensor pointers must be 16-byte aligned and contiguous.
 */
int ppu_hy_v4_ihc_boundary_launch(
    int device_id,
    void* stream,
    const void* residual_in,
    const void* x,
    const float* post,
    const float* weight,
    const float* hc_scale,
    const float* hc_base,
    const void* norm_weight,
    void* residual_out,
    float* post_out,
    void* hidden_out,
    uint8_t* fp8_out,
    uint8_t* fp8_scale_out,
    float* partials_buf,
    int num_splits,
    int scale_stride,
    int num_tokens,
    int hidden,
    float magnitude,
    float hc_eps,
    float post_eps,
    float rms_eps,
    float variance_eps,
    int round_before_norm,
    int fp8_out_enabled,
    int dtype);

/**
 * Retrieve last error message string (thread-local static buffer).
 */
const char* ppu_hy_v4_ihc_last_error(void);

#ifdef __cplusplus
}
#endif
