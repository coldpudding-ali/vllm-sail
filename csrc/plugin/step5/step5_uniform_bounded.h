// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace step5_uniform_router {
// The callback keeps forced rejection tests out of the product op's API.
template <typename Draw>
#if defined(__HGGCCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
uint32_t bounded(uint32_t value, uint32_t n, uint32_t token, uint32_t slot,
                 const Draw& draw) {
  const uint32_t threshold = (0u - n) % n;
  uint64_t retry = 0;
  while (value < threshold) {
    ++retry;
    // Disjoint from ordinary token subsequences and the next call's offset.
    const uint64_t sequence = (1ull << 63) | (retry << 32) | (token * 8ull + slot);
    value = draw(sequence);
  }
  return value % n;
}
}  // namespace step5_uniform_router
