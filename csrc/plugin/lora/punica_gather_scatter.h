// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Gather active LoRA segments from src[orig_row, :] into dst[k, :] for
// 0 <= s < num_segs with lora_indices[s] >= 0 and seg_lens[s] > 0,
// where seg_indptr[s] <= k < seg_indptr[s] + seg_lens[s] and
// orig_row = token_indices_sorted[k]. Inactive & padding rows are never touched.
int ppu_punica_gather_active_segments(
    int device_id,
    void* stream,
    const void* src,
    int64_t src_stride_m,
    void* dst,
    int64_t dst_stride_m,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    const void* token_indices_sorted,
    int idx_is_int64,
    int sorted_idx_is_int64,
    int num_segs,
    int M_total,
    int cols,
    int elem_bytes);

// Scatter active LoRA segments from src[k, :] back into dst[orig_row, :] for
// 0 <= s < num_segs with lora_indices[s] >= 0 and seg_lens[s] > 0.
// Inactive & padding rows in dst are never touched.
int ppu_punica_scatter_active_segments(
    int device_id,
    void* stream,
    const void* src,
    int64_t src_stride_m,
    void* dst,
    int64_t dst_stride_m,
    const void* seg_indptr,
    const void* seg_lens,
    const void* lora_indices,
    const void* token_indices_sorted,
    int idx_is_int64,
    int sorted_idx_is_int64,
    int num_segs,
    int M_total,
    int cols,
    int elem_bytes);

#ifdef __cplusplus
}
#endif
