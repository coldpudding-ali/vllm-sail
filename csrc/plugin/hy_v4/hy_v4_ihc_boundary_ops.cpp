// SPDX-License-Identifier: Apache-2.0
// Stable-ABI op bindings for native PPU HY V4 iHC boundary kernel under _ppu_C.

#include "hy_v4_ihc_boundary.h"
#include "libtorch_stable/torch_utils.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

namespace {

using torch::headeronly::ScalarType;

inline int checked_i32(int64_t v, const char* name) {
  STD_TORCH_CHECK(v >= 0 && v <= std::numeric_limits<int>::max(), name,
                  " exceeds int32 range");
  return static_cast<int>(v);
}

inline int to_ihc_dtype(ScalarType st) {
  if (st == ScalarType::BFloat16) return PPU_HY_V4_IHC_DTYPE_BF16;
  if (st == ScalarType::Half) return PPU_HY_V4_IHC_DTYPE_FP16;
  STD_TORCH_CHECK(
      false, "hy_v4_ihc_boundary: activation dtype must be bfloat16 or float16");
  return -1;
}

inline void check_same_ppu_device(const torch::stable::Tensor& ref,
                                  const torch::stable::Tensor& t,
                                  const char* name) {
  STD_TORCH_CHECK(t.is_cuda() && t.get_device_index() == ref.get_device_index(),
                  "hy_v4_ihc_boundary: ", name,
                  " must be on the same PPU device as residual");
}

inline bool aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

std::tuple<torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor,
           torch::stable::Tensor, torch::stable::Tensor>
ppu_hy_v4_ihc_boundary_op(
    const torch::stable::Tensor& residual,
    const std::optional<torch::stable::Tensor>& x,
    const std::optional<torch::stable::Tensor>& post,
    const torch::stable::Tensor& weight,
    const torch::stable::Tensor& hc_scale,
    const torch::stable::Tensor& hc_base,
    const std::optional<torch::stable::Tensor>& norm_weight,
    double magnitude,
    double hc_eps,
    double rms_eps,
    double variance_eps,
    bool round_before_norm,
    bool fp8_out,
    std::optional<double> post_eps) {
  bool const has_post = x.has_value();
  bool const fuse_norm = norm_weight.has_value();
  STD_TORCH_CHECK(post.has_value() == has_post,
                  "hy_v4_ihc_boundary: x and post go together");
  STD_TORCH_CHECK(residual.is_cuda(),
                  "hy_v4_ihc_boundary: residual must be a PPU tensor");
  STD_TORCH_CHECK(
      residual.dim() == 3 && residual.size(1) == PPU_HY_V4_IHC_HC_MULT,
      "hy_v4_ihc_boundary: residual must be [tokens, 4, hidden]");
  int64_t const num_tokens = residual.size(0);
  int64_t const hidden = residual.size(2);
  STD_TORCH_CHECK(
      hidden > 0 && hidden % 64 == 0 && hidden <= PPU_HY_V4_IHC_MAX_HIDDEN,
      "hy_v4_ihc_boundary: hidden must be a positive multiple of 64 and at "
      "most 8192");
  STD_TORCH_CHECK(!fp8_out || hidden % 512 == 0,
                  "hy_v4_ihc_boundary: fp8_out needs hidden % 512 == 0");

  ScalarType const act_st = residual.scalar_type();
  int const dtype = to_ihc_dtype(act_st);
  STD_TORCH_CHECK(residual.is_contiguous(),
                  "hy_v4_ihc_boundary: residual must be contiguous");

  check_same_ppu_device(residual, weight, "weight");
  check_same_ppu_device(residual, hc_scale, "hc_scale");
  check_same_ppu_device(residual, hc_base, "hc_base");

  STD_TORCH_CHECK(
      weight.scalar_type() == ScalarType::Float && weight.is_contiguous() &&
          weight.dim() == 2 && weight.size(0) == PPU_HY_V4_IHC_NUM_MIXES &&
          weight.size(1) == PPU_HY_V4_IHC_HC_MULT * hidden,
      "hy_v4_ihc_boundary: weight must be contiguous FP32 [8, 4 * hidden]");
  STD_TORCH_CHECK(
      hc_scale.scalar_type() == ScalarType::Float && hc_scale.is_contiguous() &&
          hc_scale.dim() == 1 && hc_scale.size(0) == 2 &&
          hc_base.scalar_type() == ScalarType::Float && hc_base.is_contiguous() &&
          hc_base.dim() == 1 && hc_base.size(0) == PPU_HY_V4_IHC_NUM_MIXES,
      "hy_v4_ihc_boundary: hc_scale [2] and hc_base [8] must be contiguous "
      "FP32");

  if (has_post) {
    check_same_ppu_device(residual, *x, "x");
    check_same_ppu_device(residual, *post, "post");
    STD_TORCH_CHECK(
        x->scalar_type() == act_st && x->is_contiguous() &&
            x->dim() == 2 && x->size(0) == num_tokens && x->size(1) == hidden,
        "hy_v4_ihc_boundary: x must be contiguous matching residual dtype "
        "[tokens, hidden]");
    STD_TORCH_CHECK(
        post->scalar_type() == ScalarType::Float && post->is_contiguous() &&
            post->dim() == 2 && post->size(0) == num_tokens &&
            post->size(1) == PPU_HY_V4_IHC_HC_MULT,
        "hy_v4_ihc_boundary: post must be contiguous FP32 [tokens, 4]");
  }
  if (fuse_norm) {
    check_same_ppu_device(residual, *norm_weight, "norm_weight");
    STD_TORCH_CHECK(
        norm_weight->scalar_type() == act_st && norm_weight->is_contiguous() &&
            norm_weight->dim() == 1 && norm_weight->size(0) == hidden,
        "hy_v4_ihc_boundary: norm_weight must be contiguous matching residual "
        "dtype [hidden]");
  }

  int const m = checked_i32(num_tokens, "num_tokens");
  int const h = checked_i32(hidden, "hidden");
  int64_t const scale_m = fp8_out ? ((num_tokens + 3) / 4) * 4 : 0;
  int const scale_stride = checked_i32(scale_m, "scale_stride");
  if (m > 0) {
    STD_TORCH_CHECK(
        aligned16(residual.const_data_ptr()) &&
            aligned16(weight.const_data_ptr()) &&
            aligned16(hc_scale.const_data_ptr()) &&
            aligned16(hc_base.const_data_ptr()) &&
            (!has_post || (aligned16(x->const_data_ptr()) &&
                           aligned16(post->const_data_ptr()))) &&
            (!fuse_norm || aligned16(norm_weight->const_data_ptr())),
        "hy_v4_ihc_boundary: tensors must be 16-byte aligned");
  }

  const torch::stable::accelerator::DeviceGuard device_guard(
      residual.get_device_index());

  auto hidden_out = torch::stable::new_empty(residual, {num_tokens, hidden});
  auto post_out = torch::stable::new_empty(
      residual, {num_tokens, PPU_HY_V4_IHC_HC_MULT}, ScalarType::Float);
  auto residual_out = torch::stable::new_empty(
      residual, {has_post ? num_tokens : 0, PPU_HY_V4_IHC_HC_MULT, hidden});

  // DeepGEMM UE8M0 packed scale layout: [num_tokens, hidden / 512] with
  // column-major strides (1, scale_m) where scale_m = ceil(num_tokens / 4) * 4.
  auto fp8_hidden = torch::stable::new_empty(
      residual, {fp8_out ? num_tokens : 0, hidden}, ScalarType::Float8_e4m3fn);
  auto fp8_scale = torch::stable::transpose(
      torch::stable::new_empty(residual, {fp8_out ? hidden / 512 : 0, scale_m},
                               ScalarType::Int),
      0, 1);
  fp8_scale = torch::stable::narrow(fp8_scale, 0, 0, fp8_out ? num_tokens : 0);

  if (num_tokens == 0) {
    return {hidden_out, post_out, residual_out, fp8_hidden, fp8_scale};
  }

  int const num_splits = ppu_hy_v4_ihc_choose_splits(m, h);
  STD_TORCH_CHECK(num_splits > 0, "hy_v4_ihc_boundary: unsupported hidden");

  auto partials = torch::stable::new_empty(
      residual, {num_tokens, num_splits, PPU_HY_V4_IHC_NUM_STATS},
      ScalarType::Float);

  int const dev_idx = static_cast<int>(residual.get_device_index());
  void* stream = reinterpret_cast<void*>(::get_current_cuda_stream(dev_idx));
  int const status = ppu_hy_v4_ihc_boundary_launch(
      dev_idx, stream, residual.const_data_ptr(),
      has_post ? x->const_data_ptr() : nullptr,
      has_post ? static_cast<const float*>(post->const_data_ptr()) : nullptr,
      static_cast<const float*>(weight.const_data_ptr()),
      static_cast<const float*>(hc_scale.const_data_ptr()),
      static_cast<const float*>(hc_base.const_data_ptr()),
      fuse_norm ? norm_weight->const_data_ptr() : nullptr,
      has_post ? residual_out.mutable_data_ptr() : nullptr,
      static_cast<float*>(post_out.mutable_data_ptr()),
      hidden_out.mutable_data_ptr(),
      fp8_out ? static_cast<uint8_t*>(fp8_hidden.mutable_data_ptr()) : nullptr,
      fp8_out ? static_cast<uint8_t*>(fp8_scale.mutable_data_ptr()) : nullptr,
      static_cast<float*>(partials.mutable_data_ptr()), num_splits,
      scale_stride, m, h, static_cast<float>(magnitude),
      static_cast<float>(hc_eps), static_cast<float>(post_eps.value_or(hc_eps)),
      static_cast<float>(rms_eps),
      static_cast<float>(variance_eps), round_before_norm ? 1 : 0,
      fp8_out ? 1 : 0, dtype);
  STD_TORCH_CHECK(status == PPU_HY_V4_IHC_OK, ppu_hy_v4_ihc_last_error());

  return {hidden_out, post_out, residual_out, fp8_hidden, fp8_scale};
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_ppu_C, m) {
  m.def(
      "hy_v4_ihc_boundary(Tensor residual, Tensor? x, Tensor? post, "
      "Tensor weight, Tensor hc_scale, Tensor hc_base, Tensor? norm_weight, "
      "float magnitude, float hc_eps, float rms_eps, float variance_eps, "
      "bool round_before_norm, bool fp8_out=False, float? post_eps=None) -> "
      "(Tensor, Tensor, Tensor, Tensor, Tensor)");
}

STABLE_TORCH_LIBRARY_IMPL(_ppu_C, CUDA, m) {
  m.impl("hy_v4_ihc_boundary", TORCH_BOX(&ppu_hy_v4_ihc_boundary_op));
}
