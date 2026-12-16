// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Tensor element data types supported by ppu_punica.
typedef enum {
  PPU_PUNICA_DTYPE_FP16 = 0,
  PPU_PUNICA_DTYPE_BF16 = 1,
  PPU_PUNICA_DTYPE_FP32 = 2,
} ppu_punica_dtype_t;

// Status codes returned by C ABI entry points.
typedef enum {
  PPU_PUNICA_OK = 0,
  PPU_PUNICA_ERR_INVALID_ARG = 1,
  PPU_PUNICA_ERR_RUNTIME = 2,
  PPU_PUNICA_ERR_UNSUPPORTED = 3,
} ppu_punica_status_t;

#define PPU_PUNICA_MAX_SLICES 3

/**
 * Decode multi-LoRA shrink (fused 1..3 slices in a single launch):
 *   For each slice s in [0, num_slices), token t in [0, M), rank r in [0, R):
 *     l = lora_indices[t]
 *     if l == -1 (or out of [0, num_loras)): leave y_s[t, r] untouched.
 *     else:
 *       acc = scale * sum_{k=0}^{H-1} x[t, k] * A_s[l, r, k]   (in FP32)
 *       if add_inputs: acc += y_s[t, r]                         (in FP32 before rounding)
 *       y_s[t, r] = cast<y_dtype>(acc)
 *
 * Layouts:
 *   x            : [M, H] (row stride x_stride_m), dtype in {FP16, BF16}
 *   w_ptrs[s]    : [num_loras, R, H] (lora stride w_lora_strides[s], row stride w_row_strides[s]),
 *                  dtype matching x_dtype
 *   y_ptrs[s]    : [M, R] (row stride y_row_strides[s]), dtype in {FP16, BF16, FP32}
 *   lora_indices : [M], int32 (idx_is_int64=0) or int64 (idx_is_int64=1)
 */
int ppu_punica_bgmv_shrink(
    int device_id,
    void* stream,
    const void* x,
    int64_t x_stride_m,
    const void* const* w_ptrs,
    const int64_t* w_lora_strides,
    const int64_t* w_row_strides,
    void* const* y_ptrs,
    const int64_t* y_row_strides,
    const void* lora_indices,
    int idx_is_int64,
    int num_slices,
    int M,
    int H,
    int R,
    int num_loras,
    float scale,
    int add_inputs,
    int x_dtype,
    int y_dtype);

/**
 * Decode multi-LoRA expand / expand_slice (fused 1..3 slices with per-slice offsets & widths):
 *   For each slice s in [0, num_slices), token t in [0, M), col n in [0, slice_sizes[s]):
 *     l = lora_indices[t]
 *     if l == -1 (or out of [0, num_loras)): leave y[t, ...] untouched.
 *     else:
 *       acc = scale * sum_{r=0}^{R-1} x_s[t, r] * B_s[l, n, r]  (in FP32)
 *       if add_inputs: acc += y[t, slice_offsets[s] + n]         (in FP32 before rounding)
 *       y[t, slice_offsets[s] + n] = cast<w_dtype>(acc)
 *
 * Layouts:
 *   x_ptrs[s]      : [M, R] (row stride x_row_strides[s]), dtype in {FP16, BF16, FP32}
 *   w_ptrs[s]      : [num_loras, slice_sizes[s], R] (lora/row strides per slice), dtype in {FP16, BF16}
 *   y              : [M, H_out] (row stride y_stride_m), dtype matching w_dtype
 *   slice_offsets  : [num_slices], starting output column for each slice
 *   slice_sizes    : [num_slices], output width H_s for each slice (supports asymmetric GQA)
 */
int ppu_punica_bgmv_expand(
    int device_id,
    void* stream,
    const void* const* x_ptrs,
    const int64_t* x_row_strides,
    const void* const* w_ptrs,
    const int64_t* w_lora_strides,
    const int64_t* w_row_strides,
    void* y,
    int64_t y_stride_m,
    int H_out,
    const void* lora_indices,
    int idx_is_int64,
    int num_slices,
    const int* slice_offsets,
    const int* slice_sizes,
    int M,
    int R,
    int num_loras,
    float scale,
    int add_inputs,
    int cast_acc_before_add,
    int x_dtype,
    int w_dtype);

/**
 * Prefill segmented multi-LoRA shrink (fused 1..3 slices, Tensor Core mma.sync.m16n8k16):
 *   For each segment g in [0, num_segs):
 *     seg_start = seg_indptr[g]
 *     seg_len   = (seg_lens != NULL) ? seg_lens[g] : (seg_indptr[g + 1] - seg_indptr[g])
 *     l         = lora_indices[g]
 *     if seg_len <= 0 or l == -1 (or out of [0, num_loras)): skip segment (leave y untouched)
 *     else for each slice s in [0, num_slices), t in [seg_start, seg_start + seg_len), r in [0, R):
 *       y_s[t, r] = (add_inputs ? y_s[t, r] : 0) + scale * (x[t, :] . A_s[l, r, :])  (FP32 epilogue)
 *
 * seg_indptr: [num_segs + 1] when seg_lens == NULL, or [num_segs] start offsets when seg_lens != NULL.
 */
int ppu_punica_sgmv_shrink(
    int device_id,
    void* stream,
    const void* x,
    int64_t x_stride_m,
    const void* const* w_ptrs,
    const int64_t* w_lora_strides,
    const int64_t* w_row_strides,
    void* const* y_ptrs,
    const int64_t* y_row_strides,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    int idx_is_int64,
    int num_segs,
    int num_slices,
    int M_total,
    int H,
    int R,
    int num_loras,
    float scale,
    int add_inputs,
    int x_dtype,
    int y_dtype);

/**
 * Prefill segmented multi-LoRA expand / expand_slice (fused 1..3 slices, Tensor Core mma.sync.m16n8k16):
 *   For each segment g in [0, num_segs):
 *     seg_start = seg_indptr[g]
 *     seg_len   = (seg_lens != NULL) ? seg_lens[g] : (seg_indptr[g + 1] - seg_indptr[g])
 *     l         = lora_indices[g]
 *     if seg_len <= 0 or l == -1 (or out of [0, num_loras)): skip segment (leave y untouched)
 *     else for each slice s in [0, num_slices), t in [seg_start, seg_start + seg_len), n in [0, slice_sizes[s]):
 *       y[t, slice_offsets[s] + n] = (add_inputs ? y[...] : 0) + scale * (x_s[t, :] . B_s[l, n, :])
 */
int ppu_punica_sgmv_expand(
    int device_id,
    void* stream,
    const void* const* x_ptrs,
    const int64_t* x_row_strides,
    const void* const* w_ptrs,
    const int64_t* w_lora_strides,
    const int64_t* w_row_strides,
    void* y,
    int64_t y_stride_m,
    int H_out,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    int idx_is_int64,
    int num_segs,
    int num_slices,
    const int* slice_offsets,
    const int* slice_sizes,
    int M_total,
    int R,
    int num_loras,
    float scale,
    int add_inputs,
    int cast_acc_before_add,
    int x_dtype,
    int w_dtype);

/**
 * Retrieve last error message string (thread-local static buffer).
 */
const char* ppu_punica_last_error(void);

#ifdef __cplusplus
}
#endif
