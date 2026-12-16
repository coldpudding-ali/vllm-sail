// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace step5_selector {
constexpr bool sm80_eligible(int major, int minor, int64_t width,
                             int64_t topk, bool packed) {
  return major == 8 && minor == 0 && !packed && width >= 4096 &&
         width <= 16384 && topk >= 512 && topk <= 1024;
}

constexpr bool sm80_use256(int64_t rows, int64_t width, int64_t threads,
                           bool sorted) {
  // Verified SM80 fused-sort range; raw/prefill retain the original auto threshold.
  return threads == 256 ||
         (threads == 0 && (rows >= 1000 ||
                          (sorted && width <= 8192 && rows >= 192)));
}
}  // namespace step5_selector
