#pragma once

#include "core/check.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>

namespace h3::kernels {

template <auto Kernel, bool MaxCarveout = false>
inline int configure_smem(int dyn_bytes) {
  static std::array<std::atomic<int>, 64> configured_bytes{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const int target = dyn_bytes > 0 ? dyn_bytes : 1;
  if (dev < 0 || dev >= 64 || configured_bytes[dev].load(std::memory_order_acquire) < target) {
    if constexpr (MaxCarveout) {
      CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared));
    }
    if (dyn_bytes > 0) {
      CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes));
    }
    if (dev >= 0 && dev < 64) {
      int prev = configured_bytes[dev].load(std::memory_order_relaxed);
      while (prev < target && !configured_bytes[dev].compare_exchange_weak(prev, target, std::memory_order_release)) {}
    }
  }
  return dev;
}

}
