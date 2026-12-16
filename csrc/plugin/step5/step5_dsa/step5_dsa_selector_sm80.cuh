// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included inside the selector namespace; enabled only in SM80 translation units.
__device__ __forceinline__ void step5_sm80_prefetch_scores(
    Step4DsaCachedRadixShared& storage, float const* scores, int count,
    int thread) {
  for (int base = 0; base < count; base += 4 * kThreads) {
    float prefetched[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const region = base + thread + i * kThreads;
      prefetched[i] = region < count
          ? scores[kRegisterCacheRegions + region] : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const region = base + thread + i * kThreads;
      if (region < count) storage.score_buffer[region] = prefetched[i];
    }
  }
}

// Keep warp-local compare/exchange in registers and CTA barriers between cross-warp reads/writes.
template <int Size>
__device__ __forceinline__ void step5_sm80_sort(int* buffer, int thread) {
  constexpr int Items = Size / kThreads > 0 ? Size / kThreads : 1;
  int values[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    int const index = thread + i * kThreads;
    values[i] = index < Size ? buffer[index] : 2147483647;
  }
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        int const peer = __shfl_xor_sync(0xFFFFFFFFu, values[i], j);
        bool const low = ((thread & j) == 0) == ((thread & k) == 0);
        values[i] = low ? min(values[i], peer) : max(values[i], peer);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    int const index = thread + i * kThreads;
    if (index < Size) buffer[index] = values[i];
  }
  __syncthreads();
#pragma unroll
  for (int k = 64; k <= Size; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j >= 32; j >>= 1) {
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        int const index = thread + i * kThreads;
        int const a = index < Size ? buffer[index] : 2147483647;
        int const b = index < Size ? buffer[index ^ j] : 2147483647;
        bool const low = ((index & j) == 0) == ((index & k) == 0);
        values[i] = low ? min(a, b) : max(a, b);
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        int const index = thread + i * kThreads;
        if (index < Size) buffer[index] = values[i];
      }
      __syncthreads();
    }
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        int const index = thread + i * kThreads;
        int const peer = __shfl_xor_sync(0xFFFFFFFFu, values[i], j);
        bool const low = ((index & j) == 0) == ((index & k) == 0);
        values[i] = low ? min(values[i], peer) : max(values[i], peer);
      }
    }
#pragma unroll
    for (int i = 0; i < Items; ++i) {
      int const index = thread + i * kThreads;
      if (index < Size) buffer[index] = values[i];
    }
    __syncthreads();
  }
}
