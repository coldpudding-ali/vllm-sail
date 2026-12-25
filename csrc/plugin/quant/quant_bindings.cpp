// SPDX-License-Identifier: Apache-2.0
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/util/shim_utils.h>

#include <limits>

void launch_sail_row_quant(const void*, uint8_t*, float*, int, int,
                           const float*, bool, float);

namespace {
using Tensor = torch::stable::Tensor;
using Dtype = torch::headeronly::ScalarType;

void row_quant_fp8_out(Tensor input, std::optional<Tensor> upper,
                       std::optional<double> limit, Tensor quant,
                       Tensor scales) {
  const auto device = input.get_device_index();
  STD_TORCH_CHECK(input.dim() == 2 && input.is_contiguous() &&
                      input.scalar_type() == Dtype::BFloat16,
                  "expected contiguous BF16 matrix");
  const auto rows = input.size(0);
  const auto width = input.size(1) / (limit ? 2 : 1);
  STD_TORCH_CHECK(width > 0 && width <= 8192 && width % 16 == 0 &&
                      (!limit || input.size(1) == 2 * width) &&
                      rows <= std::numeric_limits<int>::max(),
                  "unsupported row shape");
  STD_TORCH_CHECK(
      quant.get_device_index() == device && quant.is_contiguous() &&
          quant.scalar_type() == Dtype::Float8_e4m3fn && quant.dim() == 2 &&
          (reinterpret_cast<uintptr_t>(quant.mutable_data_ptr()) & 7) == 0 &&
          quant.size(0) == rows && quant.size(1) == width,
      "invalid FP8 output");
  STD_TORCH_CHECK(
      scales.get_device_index() == device && scales.is_contiguous() &&
          scales.scalar_type() == Dtype::Float && scales.dim() == 2 &&
          scales.size(0) == rows && scales.size(1) == 1,
      "invalid scale output");
  STD_TORCH_CHECK(
      !upper || (upper->get_device_index() == device && upper->numel() == 1 &&
                 upper->scalar_type() == Dtype::Float),
      "invalid scale_ub");
  const torch::stable::accelerator::DeviceGuard guard(device);
  launch_sail_row_quant(input.const_data_ptr(),
                        static_cast<uint8_t*>(quant.mutable_data_ptr()),
                        scales.mutable_data_ptr<float>(), rows, width,
                        upper ? upper->const_data_ptr<float>() : nullptr,
                        limit.has_value(), limit.value_or(0));
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_ppu_C, m) {
  m.def(
      "row_quant_fp8_out(Tensor input, Tensor? scale_ub, float? swiglu_limit, "
      "Tensor(a!) quant, Tensor(b!) scales) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(_ppu_C, CUDA, m) {
  m.impl("row_quant_fp8_out", TORCH_BOX(&row_quant_fp8_out));
}
