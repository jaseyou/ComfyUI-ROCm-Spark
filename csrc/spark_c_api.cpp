// Pure C ABI wrapper exposing tela's dual-arch (gfx1201 + gfx1100) ROCm Spark sparse attention
// to ComfyUI / PyTorch via ctypes with zero PyTorch C++ ABI coupling.

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/reblock.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace h3 {
void check(cudaError_t error, const char* expr, const char* file, int line) {
  if (error == cudaSuccess) return;
  throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expr + ": " +
                           cudaGetErrorString(error));
}
}  // namespace h3

namespace {
thread_local std::string g_last_err;

void set_err(const std::string& msg) { g_last_err = msg; }
}  // namespace

extern "C" {

const char* rocm_spark_last_error() { return g_last_err.c_str(); }

std::size_t rocm_spark_workspace_bytes(int rows, int heads, int video_tokens) {
  try {
    const std::size_t sb = h3::attn::spark_bytes(rows, heads);
    const std::size_t rb = h3::attn::reblock_bytes(video_tokens, heads);
    return std::max(sb, rb);
  } catch (const std::exception& e) {
    set_err(e.what());
    return 0;
  }
}

int rocm_spark_hilbert_samples(int gt, int gh, int gw, std::int32_t* out_samples, int max_count) {
  try {
    if (gt < 1 || gh < 1 || gw < 1 || !out_samples || max_count < 1) {
      set_err("rocm_spark_hilbert_samples: invalid grid or output buffer");
      return -1;
    }
    const std::vector<std::int32_t> s = h3::attn::hilbert_samples(std::array<int, 3>{gt, gh, gw});
    const int n = static_cast<int>(s.size());
    if (n > max_count) {
      set_err("rocm_spark_hilbert_samples: output buffer too small");
      return -1;
    }
    std::memcpy(out_samples, s.data(), std::size_t(n) * sizeof(std::int32_t));
    return n;
  } catch (const std::exception& e) {
    set_err(e.what());
    return -1;
  }
}

// q, k, v: BF16 pointers with stride (row_stride, head_stride, 1) in elements (head_dim == 128).
// out:     BF16 pointer with contiguous [rows, heads, 128] layout.
// order:   optional [heads, rows] int32 device array mapping logical row -> original row (nullptr = identity).
// samples: [video_tokens / 64] int32 device array of sample indices in [0, video_tokens).
// perm_buf:[heads, video_tokens] int32 device buffer (computed if reuse_perm==0, reused if reuse_perm!=0).
// workspace: device buffer of size >= rocm_spark_workspace_bytes(rows, heads, video_tokens).
int rocm_spark_attend(const void* q, const void* k, const void* v,
                      long long row_stride, long long head_stride,
                      int rows, int heads, int video_tokens, float topk,
                      const std::int32_t* order, const std::int32_t* samples,
                      std::int32_t* perm_buf, int reuse_perm,
                      void* workspace, std::size_t ws_bytes,
                      void* out, void* hip_stream) {
  try {
    if (!q || !k || !v || !out || !workspace || !perm_buf) {
      set_err("rocm_spark_attend: null required pointer");
      return -1;
    }
    const std::size_t need = rocm_spark_workspace_bytes(rows, heads, video_tokens);
    if (ws_bytes < need) {
      set_err("rocm_spark_attend: workspace too small (" + std::to_string(ws_bytes) + " < " + std::to_string(need) + ")");
      return -1;
    }
    auto stream = reinterpret_cast<cudaStream_t>(hip_stream);
    h3::attn::Source src{};
    src.q = reinterpret_cast<const __nv_bfloat16*>(q);
    src.k = reinterpret_cast<const __nv_bfloat16*>(k);
    src.v = reinterpret_cast<const __nv_bfloat16*>(v);
    src.row_stride = row_stride;
    src.head_stride = head_stride;
    src.input = h3::attn::Input::normed;
    src.queries = rows;

    if (!reuse_perm) {
      if (!order || !samples) {
        set_err("rocm_spark_attend: order and samples are required when reuse_perm == 0");
        return -1;
      }
      h3::attn::Domain domain{};
      domain.rows = order;
      domain.samples = samples;
      domain.video_tokens = video_tokens;
      domain.heads = heads;
      h3::attn::reblock(src, domain, nullptr, workspace, perm_buf, perm_buf, stream);
    }

    h3::attn::SparkArgs sargs{};
    sargs.rows = rows;
    sargs.heads = heads;
    sargs.video_tokens = video_tokens;
    sargs.topk = topk;
    sargs.query_permutation = perm_buf;
    sargs.key_permutation = perm_buf;

    h3::attn::spark::run_spark_ordered(
        src, sargs, order, workspace, reinterpret_cast<__nv_bfloat16*>(out),
        h3::attn::Path::mma_int8, stream);
    return 0;
  } catch (const std::exception& e) {
    set_err(e.what());
    return -1;
  }
}

std::size_t rocm_spark_dense_workspace_bytes(int rows, int heads) {
  try {
    return h3::attn::spark_bytes(rows, heads);
  } catch (const std::exception& e) {
    set_err(e.what());
    return 0;
  }
}

int rocm_spark_attend_dense(const void* q, const void* k, const void* v,
                            long long row_stride, long long head_stride,
                            int rows, int heads,
                            void* workspace, std::size_t ws_bytes,
                            void* out, void* hip_stream) {
  try {
    if (!q || !k || !v || !out || !workspace) {
      set_err("rocm_spark_attend_dense: null required pointer");
      return -1;
    }
    const std::size_t need = h3::attn::spark_bytes(rows, heads);
    if (ws_bytes < need) {
      set_err("rocm_spark_attend_dense: workspace too small (" + std::to_string(ws_bytes) + " < " +
              std::to_string(need) + ")");
      return -1;
    }
    auto stream = reinterpret_cast<cudaStream_t>(hip_stream);
    h3::attn::Source src{};
    src.q = reinterpret_cast<const __nv_bfloat16*>(q);
    src.k = reinterpret_cast<const __nv_bfloat16*>(k);
    src.v = reinterpret_cast<const __nv_bfloat16*>(v);
    src.row_stride = row_stride;
    src.head_stride = head_stride;
    src.input = h3::attn::Input::normed;
    src.queries = rows;

    h3::attn::spark::run_dense_exact_rocm(
        src, rows, heads, workspace, reinterpret_cast<__nv_bfloat16*>(out), stream);
    return 0;
  } catch (const std::exception& e) {
    set_err(e.what());
    return -1;
  }
}

}  // extern "C"
