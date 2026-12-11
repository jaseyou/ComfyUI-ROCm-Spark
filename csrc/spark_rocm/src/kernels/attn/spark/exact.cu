#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <algorithm>

namespace h3::attn::spark {
namespace {

constexpr int warps = tile / 16, threads = warps * 32;
constexpr int out_tiles = head_dim / 8;
constexpr int pv_chunks = tile / 32;
constexpr int tile_bytes = tile * head_dim;
constexpr int fp8_flush_tiles = 4;

struct ExactParams {
  const std::int8_t* q;
  const float* q_scale;
  const std::int8_t* k;
  const float2* k_scale;
  const std::int8_t* v_t;
  const float* v_scale;
  const std::uint16_t* keys;
  const std::int32_t* key_count;
  const std::int8_t* summary_k;
  const float2* summary_scale;
  const std::int8_t* summary_v;
  const std::uint32_t* unrouted;
  const std::int32_t* query_permutation;
  const std::int32_t* order;
  __nv_bfloat16* out;
  int video_tokens, queries, rows, heads, tiles, padded, sink_first;
  float pv_tau;
};

namespace ptx = h3::attn::ptx;

__global__ void __launch_bounds__(256) convert_v_to_e4m3(std::int8_t* __restrict__ data, std::size_t n_uint4) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  uint4* ptr = reinterpret_cast<uint4*>(data);
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_uint4; i += stride) {
    uint4 v = ptr[i];
    v.x = s8x4_to_e4m3x4(v.x);
    v.y = s8x4_to_e4m3x4(v.y);
    v.z = s8x4_to_e4m3x4(v.z);
    v.w = s8x4_to_e4m3x4(v.w);
    ptr[i] = v;
  }
}

__device__ __forceinline__ uint32_t k_ld_addr(uint32_t sk_base, int lane, int nt, int j) {
  return sk_base + ptx::swizzle_xor8(lane & 7, 4 * j + (lane >> 3), k_row) + uint32_t(nt * 8 * k_row);
}

__device__ __forceinline__ uint32_t v_ld_addr(uint32_t sv_base, int lane, int nt) {
  return sv_base + ptx::swizzle64(lane & 7, lane >> 3) + uint32_t(nt * 8 * tile);
}

__device__ __forceinline__ void tile_qk_scores(uint32_t sk_base, const uint32_t (&qa)[k_chunks][4],
                                               const float2* pairs, const float (&q_scale)[2], int lane,
                                               float (&p)[k_score_tiles][4], float (&bmax)[2]) {
  const int qd = lane & 3;
  const uint32_t k0 = sk_base + ptx::swizzle_xor8(lane & 7, lane >> 3, k_row);
  const uint32_t k1 = sk_base + ptx::swizzle_xor8(lane & 7, 4 + (lane >> 3), k_row);
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    std::int32_t s_acc[4] = {0, 0, 0, 0};
    {
      uint32_t b[4];
      ptx::ldsm4(b, k0 + uint32_t(nt * 8 * k_row));
      ptx::mma_s8_sat(s_acc, qa[0], b[0], b[1]);
      ptx::mma_s8_sat(s_acc, qa[1], b[2], b[3]);
    }
    {
      uint32_t b[4];
      ptx::ldsm4(b, k1 + uint32_t(nt * 8 * k_row));
      ptx::mma_s8_sat(s_acc, qa[2], b[0], b[1]);
      ptx::mma_s8_sat(s_acc, qa[3], b[2], b[3]);
    }
    const float4 kb4 = *reinterpret_cast<const float4*>(pairs + nt * 8 + qd * 2);
    p[nt][0] = fmaf(__int2float_rn(s_acc[0]), q_scale[0] * kb4.x, kb4.y);
    p[nt][1] = fmaf(__int2float_rn(s_acc[1]), q_scale[0] * kb4.z, kb4.w);
    p[nt][2] = fmaf(__int2float_rn(s_acc[2]), q_scale[1] * kb4.x, kb4.y);
    p[nt][3] = fmaf(__int2float_rn(s_acc[3]), q_scale[1] * kb4.z, kb4.w);
  }
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    bmax[0] = fmaxf(bmax[0], p[nt][0]);
    bmax[0] = fmaxf(bmax[0], p[nt][1]);
    bmax[1] = fmaxf(bmax[1], p[nt][2]);
    bmax[1] = fmaxf(bmax[1], p[nt][3]);
  }
}

__device__ __forceinline__ void tile_qk_summary_scores(uint32_t sk_base, const uint32_t (&qa)[k_chunks][4],
                                                       const float2* pairs, const float (&q_scale)[2], int lane,
                                                       int base, int tiles, std::uint32_t bits0, std::uint32_t bits1,
                                                       float (&p)[k_score_tiles][4], float (&bmax)[2], bool (&has)[2]) {
  const int qd = lane & 3;
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    std::int32_t s_acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t b[4];
      ptx::ldsm4(b, k_ld_addr(sk_base, lane, nt, j));
      ptx::mma_s8_sat(s_acc, qa[2 * j], b[0], b[1]);
      ptx::mma_s8_sat(s_acc, qa[2 * j + 1], b[2], b[3]);
    }
    const int c0 = nt * 8 + qd * 2;
    const float4 kb4 = *reinterpret_cast<const float4*>(pairs + c0);
    const int local0 = key_of(c0), local1 = key_of(c0 + 1);
    const bool is_live0 = (base + local0) < tiles && ((local0 < 32 ? bits0 : bits1) & (1u << (local0 & 31)));
    const bool is_live1 = (base + local1) < tiles && ((local1 < 32 ? bits0 : bits1) & (1u << (local1 & 31)));
    const float k0s = is_live0 ? kb4.x : 0.f, m0 = is_live0 ? kb4.y : k_neg;
    const float k1s = is_live1 ? kb4.z : 0.f, m1 = is_live1 ? kb4.w : k_neg;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int row = e >> 1;
      const float s = (e & 1) ? fmaf(__int2float_rn(s_acc[e]), q_scale[row] * k1s, m1)
                              : fmaf(__int2float_rn(s_acc[e]), q_scale[row] * k0s, m0);
      p[nt][e] = s;
      if (s > k_masked) {
        has[row] = true;
        bmax[row] = fmaxf(bmax[row], s);
      }
    }
  }
}

template <bool is_guarded, bool double_buf, bool use_fp8>
__device__ __forceinline__ void tile_softmax_pv(float (&p)[k_score_tiles][4], float (&bmax)[2], bool (&has)[2],
                                                uint32_t sv_base, int lane, float pv_tau, float (&m_r)[2],
                                                float (&l_r)[2], float (&c_r)[2], float (&o_acc)[out_tiles][4],
                                                uint32_t (&o16)[out_tiles][2], int& acc_n) {
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
    bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
    if constexpr (is_guarded) {
      has[0] |= __shfl_xor_sync(0xffffffffu, int(has[0]), off);
      has[1] |= __shfl_xor_sync(0xffffffffu, int(has[1]), off);
    }
  }

  const bool need0 = (!is_guarded || has[0]) && (bmax[0] > m_r[0] + pv_tau);
  const bool need1 = (!is_guarded || has[1]) && (bmax[1] > m_r[1] + pv_tau);
  if (!__any_sync(0xffffffffu, need0 || need1)) return;

  if constexpr (use_fp8) {
    const bool up0 = (!is_guarded || has[0]) && (bmax[0] > m_r[0]);
    const bool up1 = (!is_guarded || has[1]) && (bmax[1] > m_r[1]);
    if (__any_sync(0xffffffffu, up0 || up1)) {
      if (acc_n > 0) {
        ptx::flush_f16(o16, o_acc);
        acc_n = 0;
      }
      const float a0 = up0 ? exp2f(m_r[0] - bmax[0]) : 1.f;
      const float a1 = up1 ? exp2f(m_r[1] - bmax[1]) : 1.f;
      m_r[0] = up0 ? bmax[0] : m_r[0];
      m_r[1] = up1 ? bmax[1] : m_r[1];
      l_r[0] *= a0;
      l_r[1] *= a1;
#pragma unroll
      for (int nt = 0; nt < out_tiles; ++nt) {
        o_acc[nt][0] *= a0, o_acc[nt][1] *= a0;
        o_acc[nt][2] *= a1, o_acc[nt][3] *= a1;
      }
    }

    const float off0 = (is_guarded && !has[0]) ? 3.0e38f : m_r[0] - 8.0f;
    const float off1 = (is_guarded && !has[1]) ? 3.0e38f : m_r[1] - 8.0f;
    float sum0 = 0.f, sum1 = 0.f;
    uint32_t pa[pv_chunks][4];
#pragma unroll
    for (int kk = 0; kk < pv_chunks; ++kk) {
      const int b0 = 4 * kk, b1 = b0 + 1, b2 = b0 + 2, b3 = b0 + 3;
      const float e00 = exp2f(p[b0][0] - off0), e01 = exp2f(p[b0][1] - off0);
      const float e10 = exp2f(p[b1][0] - off0), e11 = exp2f(p[b1][1] - off0);
      const float e20 = exp2f(p[b2][0] - off0), e21 = exp2f(p[b2][1] - off0);
      const float e30 = exp2f(p[b3][0] - off0), e31 = exp2f(p[b3][1] - off0);
      sum0 += (e00 + e01) + (e10 + e11) + (e20 + e21) + (e30 + e31);
      pa[kk][0] = ptx::pack_e4m3(e00, e01, e10, e11);
      pa[kk][2] = ptx::pack_e4m3(e20, e21, e30, e31);
      const float f02 = exp2f(p[b0][2] - off1), f03 = exp2f(p[b0][3] - off1);
      const float f12 = exp2f(p[b1][2] - off1), f13 = exp2f(p[b1][3] - off1);
      const float f22 = exp2f(p[b2][2] - off1), f23 = exp2f(p[b2][3] - off1);
      const float f32 = exp2f(p[b3][2] - off1), f33 = exp2f(p[b3][3] - off1);
      sum1 += (f02 + f03) + (f12 + f13) + (f22 + f23) + (f32 + f33);
      pa[kk][1] = ptx::pack_e4m3(f02, f03, f12, f13);
      pa[kk][3] = ptx::pack_e4m3(f22, f23, f32, f33);
    }
    l_r[0] += sum0;
    l_r[1] += sum1;

    const uint32_t v0 = sv_base + ptx::swizzle64(lane & 7, lane >> 3);
    uint32_t b[2][4];
    ptx::ldsm4(b[0], v0);
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      if (nt + 1 < out_tiles) ptx::ldsm4(b[(nt + 1) & 1], v0 + uint32_t((nt + 1) * 8 * tile));
      ptx::mma_e4m3_f16(o16[nt], pa[0], b[nt & 1][0], b[nt & 1][1]);
      ptx::mma_e4m3_f16(o16[nt], pa[1], b[nt & 1][2], b[nt & 1][3]);
    }
    if (++acc_n == fp8_flush_tiles) {
      ptx::flush_f16(o16, o_acc);
      acc_n = 0;
    }
    return;
  }

  if constexpr (is_guarded) {
    if (!has[0]) bmax[0] = c_r[0];
    if (!has[1]) bmax[1] = c_r[1];
  }
  const float alpha0 = exp2f(c_r[0] - bmax[0]);
  const float alpha1 = exp2f(c_r[1] - bmax[1]);
  c_r[0] = bmax[0], c_r[1] = bmax[1];
  m_r[0] = fmaxf(m_r[0], bmax[0]);
  m_r[1] = fmaxf(m_r[1], bmax[1]);
  const float off0 = is_guarded && !has[0] ? 3.0e38f : bmax[0] - 7.99435344f;
  const float off1 = is_guarded && !has[1] ? 3.0e38f : bmax[1] - 7.99435344f;
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    p[nt][0] = exp2f(p[nt][0] - off0);
    p[nt][1] = exp2f(p[nt][1] - off0);
    p[nt][2] = exp2f(p[nt][2] - off1);
    p[nt][3] = exp2f(p[nt][3] - off1);
  }
  uint32_t pa[pv_chunks][4];
  uint32_t li[2] = {0, 0};
#pragma unroll
  for (int kk = 0; kk < pv_chunks; ++kk) {
    const int b0 = 4 * kk, b1 = b0 + 1, b2 = b0 + 2, b3 = b0 + 3;
    pa[kk][0] = ptx::pack_u8(p[b0][0], p[b0][1], p[b1][0], p[b1][1]);
    pa[kk][1] = ptx::pack_u8(p[b0][2], p[b0][3], p[b1][2], p[b1][3]);
    pa[kk][2] = ptx::pack_u8(p[b2][0], p[b2][1], p[b3][0], p[b3][1]);
    pa[kk][3] = ptx::pack_u8(p[b2][2], p[b2][3], p[b3][2], p[b3][3]);
    li[0] = __dp4a(pa[kk][0], 0x01010101u, li[0]);
    li[0] = __dp4a(pa[kk][2], 0x01010101u, li[0]);
    li[1] = __dp4a(pa[kk][1], 0x01010101u, li[1]);
    li[1] = __dp4a(pa[kk][3], 0x01010101u, li[1]);
  }
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    li[0] += __shfl_xor_sync(0xffffffffu, li[0], off);
    li[1] += __shfl_xor_sync(0xffffffffu, li[1], off);
  }
  l_r[0] = l_r[0] * alpha0 + __int2float_rn(std::int32_t(li[0]));
  l_r[1] = l_r[1] * alpha1 + __int2float_rn(std::int32_t(li[1]));

  if constexpr (double_buf) {
    uint32_t b[2][4];
    ptx::ldsm4(b[0], v_ld_addr(sv_base, lane, 0));
    std::int32_t d[2][4];
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      if (nt + 1 < out_tiles) ptx::ldsm4(b[(nt + 1) & 1], v_ld_addr(sv_base, lane, nt + 1));
      std::int32_t (&cur)[4] = d[nt & 1];
      cur[0] = 0, cur[1] = 0, cur[2] = 0, cur[3] = 0;
      ptx::mma_u8s8_sat(cur, pa[0], b[nt & 1][0], b[nt & 1][1]);
      ptx::mma_u8s8_sat(cur, pa[1], b[nt & 1][2], b[nt & 1][3]);
      if (nt > 0) {
        const std::int32_t (&prev)[4] = d[(nt - 1) & 1];
        o_acc[nt - 1][0] = fmaf(o_acc[nt - 1][0], alpha0, __int2float_rn(prev[0]));
        o_acc[nt - 1][1] = fmaf(o_acc[nt - 1][1], alpha0, __int2float_rn(prev[1]));
        o_acc[nt - 1][2] = fmaf(o_acc[nt - 1][2], alpha1, __int2float_rn(prev[2]));
        o_acc[nt - 1][3] = fmaf(o_acc[nt - 1][3], alpha1, __int2float_rn(prev[3]));
      }
    }
    const std::int32_t (&last)[4] = d[(out_tiles - 1) & 1];
    o_acc[out_tiles - 1][0] = fmaf(o_acc[out_tiles - 1][0], alpha0, __int2float_rn(last[0]));
    o_acc[out_tiles - 1][1] = fmaf(o_acc[out_tiles - 1][1], alpha0, __int2float_rn(last[1]));
    o_acc[out_tiles - 1][2] = fmaf(o_acc[out_tiles - 1][2], alpha1, __int2float_rn(last[2]));
    o_acc[out_tiles - 1][3] = fmaf(o_acc[out_tiles - 1][3], alpha1, __int2float_rn(last[3]));
  } else {
    const uint32_t v0 = sv_base + ptx::swizzle64(lane & 7, lane >> 3);
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      uint32_t b[4];
      ptx::ldsm4(b, v0 + uint32_t(nt * 8 * tile));
      std::int32_t d[4] = {0, 0, 0, 0};
      ptx::mma_u8s8_sat(d, pa[0], b[0], b[1]);
      ptx::mma_u8s8_sat(d, pa[1], b[2], b[3]);
      o_acc[nt][0] = fmaf(o_acc[nt][0], alpha0, __int2float_rn(d[0]));
      o_acc[nt][1] = fmaf(o_acc[nt][1], alpha0, __int2float_rn(d[1]));
      o_acc[nt][2] = fmaf(o_acc[nt][2], alpha1, __int2float_rn(d[2]));
      o_acc[nt][3] = fmaf(o_acc[nt][3], alpha1, __int2float_rn(d[3]));
    }
  }
}

__device__ __forceinline__ void load_q_frags(const ExactParams& pm, int h, int q_row0, int lane,
                                             uint32_t (&qa)[k_chunks][4], float (&qsc)[2]) {
  const int qd = lane & 3;
  const int r0 = min(q_row0, pm.rows - 1), r1 = min(q_row0 + 8, pm.rows - 1);
  const std::int8_t* p0 = pm.q + (std::size_t(h) * pm.rows + r0) * head_dim + qd * 4;
  const std::int8_t* p1 = pm.q + (std::size_t(h) * pm.rows + r1) * head_dim + qd * 4;
#pragma unroll
  for (int kc = 0; kc < k_chunks; ++kc) {
    qa[kc][0] = *reinterpret_cast<const uint32_t*>(p0 + kc * 32);
    qa[kc][2] = *reinterpret_cast<const uint32_t*>(p0 + kc * 32 + 16);
    qa[kc][1] = *reinterpret_cast<const uint32_t*>(p1 + kc * 32);
    qa[kc][3] = *reinterpret_cast<const uint32_t*>(p1 + kc * 32 + 16);
  }
  qsc[0] = pm.q_scale[std::size_t(h) * pm.rows + r0] * k_scale_log2;
  qsc[1] = pm.q_scale[std::size_t(h) * pm.rows + r1] * k_scale_log2;
}

template <bool use_fp8>
__device__ __forceinline__ void store_epilogue(const ExactParams& pm, int h, int q_row0, int lane,
                                               float (&l_r)[2], const float (&o_acc)[out_tiles][4]) {
  if constexpr (use_fp8) {
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], off);
      l_r[1] += __shfl_xor_sync(0xffffffffu, l_r[1], off);
    }
  }
  const int qd = lane & 3;
  constexpr float v_rescale = use_fp8 ? (127.0f / k_fp8_v_max) : 1.0f;
  const float inv0 = v_rescale / fmaxf(l_r[0], 1e-30f), inv1 = v_rescale / fmaxf(l_r[1], 1e-30f);
  const int r0_e = q_row0 < pm.rows ? map_row(q_row0, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) : pm.queries;
  const int r1_e =
      q_row0 + 8 < pm.rows ? map_row(q_row0 + 8, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) : pm.queries;
  __nv_bfloat16* orow0 = r0_e < pm.queries ? pm.out + (std::size_t(r0_e) * pm.heads + h) * head_dim : nullptr;
  __nv_bfloat16* orow1 = r1_e < pm.queries ? pm.out + (std::size_t(r1_e) * pm.heads + h) * head_dim : nullptr;
  const float* vs_h = pm.v_scale + h * head_dim;
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    const int c = nt * 8 + qd * 2;
    const float2 vs = *reinterpret_cast<const float2*>(vs_h + c);
    if (orow0)
      *reinterpret_cast<__nv_bfloat162*>(orow0 + c) =
          __floats2bfloat162_rn(o_acc[nt][0] * inv0 * vs.x, o_acc[nt][1] * inv0 * vs.y);
    if (orow1)
      *reinterpret_cast<__nv_bfloat162*>(orow1 + c) =
          __floats2bfloat162_rn(o_acc[nt][2] * inv1 * vs.x, o_acc[nt][3] * inv1 * vs.y);
  }
}

template <bool use_fp8>
__device__ __forceinline__ void zero_accum(float (&o_acc)[out_tiles][4], uint32_t (&o16)[out_tiles][2]) {
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    o_acc[nt][0] = 0.f, o_acc[nt][1] = 0.f, o_acc[nt][2] = 0.f, o_acc[nt][3] = 0.f;
    if constexpr (use_fp8) o16[nt][0] = 0u, o16[nt][1] = 0u;
  }
}

template <bool use_fp8, int d_warps>
__global__ void __launch_bounds__(d_warps * 32, 1) exact_dense_kernel(const ExactParams pm) {
  constexpr int d_threads = d_warps * 32;
  const int lane = int(threadIdx.x) & 31;
  if (pm.queries < pm.rows) {
    const int tid = int(threadIdx.x), h = int(blockIdx.y);
    const int block_row0 = pm.sink_first * tile + int(blockIdx.x) * (d_warps * 16);
    bool any_active = false;
    for (int t = tid; t < d_warps * 16; t += d_threads) {
      const int r = block_row0 + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t base = ptx::to_smem(smem);
  constexpr int stage_kv = 2 * tile_bytes;
  constexpr int ss_off = 2 * stage_kv;

  if (int(threadIdx.x) < d_warps * 16) {
    const int r = min(pm.sink_first * tile + int(blockIdx.x) * (d_warps * 16) + int(threadIdx.x), pm.rows - 1);
    reinterpret_cast<float*>(smem + ss_off + 1024)[int(threadIdx.x)] = pm.q_scale[std::size_t(blockIdx.y) * pm.rows + r] * k_scale_log2;
  }
  uint32_t qa[k_chunks][4];
  {
    float dummy_qsc[2];
    const int q_row0 = pm.sink_first * tile + int(blockIdx.x) * (d_warps * 16) + (int(threadIdx.x) >> 5) * 16 + (lane >> 2);
    load_q_frags(pm, int(blockIdx.y), q_row0, lane, qa, dummy_qsc);
  }

  float o_acc[out_tiles][4];
  uint32_t o16[out_tiles][2];
  int acc_n = 0;
  zero_accum<use_fp8>(o_acc, o16);
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f}, c_r[2] = {k_neg, k_neg};

  auto stage_tile = [&](int kb, int buf) {
    const std::size_t b = std::size_t(blockIdx.y) * pm.tiles + kb;
    const uint32_t sbase = base + (buf << 14);
    const std::int8_t* k_src = pm.k + b * tile_bytes;
    const std::int8_t* v_src = pm.v_t + b * tile_bytes;
#pragma unroll 1
    for (int idx = int(threadIdx.x); idx < 512; idx += d_threads) {
      const int kr = idx >> 3, kc = idx & 7;
      ptx::cp_async16(sbase + ptx::swizzle_xor8(kr, kc, k_row), k_src + idx * 16);
      const int vr = idx >> 2, vc = idx & 3;
      ptx::cp_async16(sbase + tile_bytes + ptx::swizzle64(vr, vc), v_src + idx * 16);
    }
    if (int(threadIdx.x) < 32)
      ptx::cp_async16(base + ss_off + (buf << 9) + int(threadIdx.x) * 16, pm.k_scale + b * tile + int(threadIdx.x) * 2);
  };

  if (pm.tiles > 0) stage_tile(pm.tiles - 1, 0);
  commit_copies();
#pragma unroll 1
  for (int step = 0; step < pm.tiles; ++step) {
    const int cur = step & 1;
    wait_copies<0>();
    __syncthreads();
    const int next_kb = pm.tiles - 2 - step;
    if (next_kb >= 0) stage_tile(next_kb, cur ^ 1);
    commit_copies();

    const float2* ss = reinterpret_cast<const float2*>(smem + ss_off + (cur << 9));
    float p[k_score_tiles][4];
    float bmax[2] = {use_fp8 ? k_neg : (m_r[0] - 20.f), use_fp8 ? k_neg : (m_r[1] - 20.f)};
    bool has[2] = {true, true};
    const float* qsc_p = reinterpret_cast<const float*>(smem + ss_off + 1024) + (int(threadIdx.x) >> 5) * 16 + (lane >> 2);
    const float qsc_cur[2] = {qsc_p[0], qsc_p[8]};
    const uint32_t sbase = base + (cur << 14);
    tile_qk_scores(sbase, qa, ss, qsc_cur, lane, p, bmax);
    tile_softmax_pv<false, false, use_fp8>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc, o16, acc_n);
  }
  wait_copies<0>();

  const int q_row0 = pm.sink_first * tile + int(blockIdx.x) * (d_warps * 16) + (int(threadIdx.x) >> 5) * 16 + (lane >> 2);
  if constexpr (use_fp8) { if (acc_n > 0) ptx::flush_f16(o16, o_acc); }
  store_epilogue<use_fp8>(pm, int(blockIdx.y), q_row0, lane, l_r, o_acc);
}

// 4-warp CTA x 2 CTAs/SM = 8 warps/SM (255 regs/thread, 0 spills on sm_86/sm_89) with 4-tile FP16->FP32 accum flush.
template <bool use_fp8, int min_blocks>
__global__ void __launch_bounds__(threads, min_blocks) exact_sparse_kernel(const ExactParams pm) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int q_block = int(blockIdx.x), h = blockIdx.y;

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < tile; t += threads) {
      const int r = q_block * tile + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  constexpr int stages = 2;
  __shared__ __align__(128) unsigned char smem[stages * (2 * tile_bytes + tile * 8)];
  const uint32_t base = ptx::to_smem(smem);
  constexpr int stage_bytes = 2 * tile_bytes + tile * 8;

  const int q_row0 = q_block * tile + (tid >> 5) * 16 + (lane >> 2);
  uint32_t qa[k_chunks][4];
  float qsc[2];
  load_q_frags(pm, h, q_row0, lane, qa, qsc);

  float o_acc[out_tiles][4];
  uint32_t o16[out_tiles][2];
  int acc_n = 0;
  zero_accum<use_fp8>(o_acc, o16);
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f}, c_r[2] = {k_neg, k_neg};

  const uint32_t k_off = ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
  const uint32_t v_off = tile_bytes + ptx::swizzle64(tid >> 2, tid & 3);
  auto copy_tile = [&](const std::int8_t* k_src, const std::int8_t* v_src, const float2* pair_src, int buf) {
    const uint32_t sbase = base + buf * stage_bytes;
    const std::int8_t* ks = k_src + tid * 16;
    const std::int8_t* vs = v_src + tid * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ptx::cp_async16(sbase + k_off + i * 2048, ks + i * 2048);
      ptx::cp_async16(sbase + v_off + i * 2048, vs + i * 2048);
    }
    if (tid < 32) ptx::cp_async16(sbase + 2 * tile_bytes + tid * 16, pair_src + tid * 2);
  };

  const std::size_t tile_of_head = std::size_t(h) * pm.tiles + q_block;
  const int n_blocks = pm.key_count[tile_of_head];
  const std::uint16_t* my_keys = pm.keys + tile_of_head * pm.tiles;
  const std::size_t h_tiles = std::size_t(h) * pm.tiles;

  if (n_blocks > 0) {
    const std::size_t b0 = h_tiles + my_keys[0];
    copy_tile(pm.k + b0 * tile_bytes, pm.v_t + b0 * tile_bytes, pm.k_scale + b0 * tile, 0);
  }
  commit_copies();
#pragma unroll 1
  for (int kb = 0; kb < n_blocks; ++kb) {
    const int cur = kb & 1;
    wait_copies<0>();
    __syncthreads();
    if (kb + 1 < n_blocks) {
      const std::size_t b_next = h_tiles + my_keys[kb + 1];
      copy_tile(pm.k + b_next * tile_bytes, pm.v_t + b_next * tile_bytes, pm.k_scale + b_next * tile, cur ^ 1);
    }
    commit_copies();

    const uint32_t sbase = base + cur * stage_bytes;
    const float2* ss = reinterpret_cast<const float2*>(smem + cur * stage_bytes + 2 * tile_bytes);
    float p[k_score_tiles][4];
    float bmax[2] = {use_fp8 ? k_neg : (m_r[0] - 20.f), use_fp8 ? k_neg : (m_r[1] - 20.f)};
    bool has[2] = {true, true};
    tile_qk_scores(sbase, qa, ss, qsc, lane, p, bmax);
    tile_softmax_pv<false, true, use_fp8>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc, o16, acc_n);
  }

  wait_copies<0>();
  __syncthreads();
  const int words = (pm.tiles + 31) >> 5;
  const std::uint32_t* my_bits = pm.unrouted + tile_of_head * words;
  const int groups = (pm.tiles + tile - 1) / tile;
  const std::size_t h_groups = std::size_t(h) * (pm.padded / tile);
  int group = next_summary_group(my_bits, 0, groups, pm.tiles, lane);
  if (group < groups) {
    const std::size_t g_off = std::size_t(h) * pm.padded + group * tile;
    copy_tile(pm.summary_k + g_off * head_dim, pm.summary_v + (h_groups + group) * tile_bytes,
              pm.summary_scale + g_off, 0);
  }
  commit_copies();
  int cur = 0;
#pragma unroll 1
  while (group < groups) {
    wait_copies<0>();
    __syncthreads();
    const int n_group = next_summary_group(my_bits, group + 1, groups, pm.tiles, lane);
    if (n_group < groups) {
      const std::size_t g_off = std::size_t(h) * pm.padded + n_group * tile;
      copy_tile(pm.summary_k + g_off * head_dim, pm.summary_v + (h_groups + n_group) * tile_bytes,
                pm.summary_scale + g_off, cur ^ 1);
    }
    commit_copies();

    const int sum_base = group * tile, word = group * 2;
    const std::uint32_t bits0 = __shfl_sync(0xffffffffu, lane == 0 ? my_bits[word] : 0u, 0);
    const std::uint32_t bits1 =
        __shfl_sync(0xffffffffu, (lane == 0 && sum_base + 32 < pm.tiles) ? my_bits[word + 1] : 0u, 0);
    const uint32_t sbase = base + cur * stage_bytes;
    const float2* ss = reinterpret_cast<const float2*>(smem + cur * stage_bytes + 2 * tile_bytes);
    float p[k_score_tiles][4];
    float bmax[2] = {use_fp8 ? k_neg : (m_r[0] - 20.f), use_fp8 ? k_neg : (m_r[1] - 20.f)};
    bool has[2] = {false, false};
    tile_qk_summary_scores(sbase, qa, ss, qsc, lane, sum_base, pm.tiles, bits0, bits1, p, bmax, has);
    tile_softmax_pv<true, true, use_fp8>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc, o16,
                                         acc_n);
    group = n_group;
    cur ^= 1;
  }
  wait_copies<0>();

  if constexpr (use_fp8) { if (acc_n > 0) ptx::flush_f16(o16, o_acc); }
  store_epilogue<use_fp8>(pm, h, q_row0, lane, l_r, o_acc);
}

#if defined(TELA_ROCM)

extern "C" __device__ float __ocml_native_exp2_f32(float);

struct RocmSparkSmem {
  // +16B row padding gives 36 banks/row (k) and 20 banks/row (v_t):
  // gcd(36, 32) = gcd(20, 32) = 4 -> zero LDS bank conflicts on both gfx1201 and gfx1100
  // while keeping 19.5 KiB total (still 3 workgroups/CU on 64 KiB LDS).
  alignas(128) std::int8_t k[64][144];
  alignas(128) std::int8_t v_t[128][80];
  alignas(16) float2 ks[64];
};

__device__ __forceinline__ void rocm_lds_barrier() {
#if defined(__gfx1201__) || defined(__gfx1200__)
  // Avoid HIP __syncthreads()'s global_inv scope:SCOPE_SE on RDNA4, which flushes
  // the entire Shader Engine L1/L0 cache on every tile iteration. All tile K/V global
  // inputs are read-only; LDS coherence only needs dscnt drain + workgroup barrier.
  asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ float rocm_fast_exp2(float x) {
  // Use LLVM/OCML native intrinsic (NOT inline asm!) so AMDGPUInsertDelayAlu emits
  // exact TRANS32 hazard waits (s_waitcnt_depctr on gfx11, s_delay_alu TRANS32_DEP on gfx12).
  return __ocml_native_exp2_f32(x);
}

__device__ __forceinline__ std::uint32_t rocm_pack_u8_hw(float a, float b, float c, float d) {
  // Hardware v_cvt_pk_u8_f32 performs IEEE round-to-nearest-even and saturates to [0, 255].
  std::uint32_t r = __builtin_amdgcn_cvt_pk_u8_f32(a, 0, 0u);
  r = __builtin_amdgcn_cvt_pk_u8_f32(b, 1, r);
  r = __builtin_amdgcn_cvt_pk_u8_f32(c, 2, r);
  r = __builtin_amdgcn_cvt_pk_u8_f32(d, 3, r);
  return r;
}

__global__ void __launch_bounds__(128, 3) exact_sparse_rocm_gfx12(const ExactParams pm) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
#if defined(__gfx1201__) || defined(__gfx1200__)
  constexpr bool kGfx12 = true;
#else
  constexpr bool kGfx12 = false;
#endif
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int q_block = int(blockIdx.x);
  const int h = int(blockIdx.y);

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < tile; t += 128) {
      const int r = q_block * tile + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  __shared__ RocmSparkSmem sm;

  const int q_row = min(q_block * tile + warp * 16 + m_idx, pm.rows - 1);
  const std::int8_t* q_ptr = pm.q + (std::size_t(h) * pm.rows + q_row) * head_dim;
#if defined(__gfx1201__) || defined(__gfx1200__)
  ptx::rocm_int2v q_reg[8];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    q_reg[kk] = *reinterpret_cast<const ptx::rocm_int2v*>(q_ptr + kk * 16 + k_hi * 8);
  }
#else
  ptx::rocm_int4v q_reg[8];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    q_reg[kk] = *reinterpret_cast<const ptx::rocm_int4v*>(q_ptr + kk * 16);
  }
#endif
  const float q_sc = pm.q_scale[std::size_t(h) * pm.rows + q_row] * k_scale_log2;

  ptx::rocm_float8 o_acc[8];
#pragma unroll
  for (int dp = 0; dp < 8; ++dp) o_acc[dp] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = k_neg;
  float l_sum = 0.f;

  auto load_kv_tile = [&](const std::int8_t* k_src, const std::int8_t* v_src, const float2* ks_src) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 128;
      *reinterpret_cast<uint4*>(&sm.k[idx >> 3][(idx & 7) << 4]) = *reinterpret_cast<const uint4*>(k_src + idx * 16);
      *reinterpret_cast<uint4*>(&sm.v_t[idx >> 2][(idx & 3) << 4]) = *reinterpret_cast<const uint4*>(v_src + idx * 16);
    }
    if (tid < 64) sm.ks[tid] = ks_src[tid];
    rocm_lds_barrier();
  };

  auto run_pv_u8 = [&](const float (&scores)[4][8], float tile_max, bool any_valid) {
    constexpr float kU8Shift = 7.99435344f;
    if (!__any_sync(0xffffffffu, any_valid && (tile_max > m_max + pm.pv_tau))) return;
    if (any_valid && tile_max > m_max) {
      const float alpha = (m_max > k_masked) ? rocm_fast_exp2(m_max - tile_max) : 0.f;
      m_max = tile_max;
      l_sum *= alpha;
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[dp][i] *= alpha;
      }
    }
#if defined(__gfx1201__) || defined(__gfx1200__)
    ptx::rocm_int2v p_u8[4];
    unsigned int tile_sum = 0u;
    const float ref = kU8Shift - m_max;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      // v_exp_f32(k_neg + ref) == 0.0f natively; no masked branch needed.
      const std::uint32_t u0 = rocm_pack_u8_hw(
          rocm_fast_exp2(scores[nt][0] + ref), rocm_fast_exp2(scores[nt][1] + ref),
          rocm_fast_exp2(scores[nt][2] + ref), rocm_fast_exp2(scores[nt][3] + ref));
      const std::uint32_t u1 = rocm_pack_u8_hw(
          rocm_fast_exp2(scores[nt][4] + ref), rocm_fast_exp2(scores[nt][5] + ref),
          rocm_fast_exp2(scores[nt][6] + ref), rocm_fast_exp2(scores[nt][7] + ref));
      // 1 single shuffle per nt instead of 8 float shuffles!
      const std::uint32_t u_peer = __shfl_xor(k_hi ? u0 : u1, 16);
      const std::uint32_t lo = k_hi ? u_peer : u0;
      const std::uint32_t hi = k_hi ? u1 : u_peer;
      const std::uint32_t w0 = __byte_perm(lo, hi, 0x5410u);
      const std::uint32_t w1 = __byte_perm(lo, hi, 0x7632u);
      p_u8[nt][0] = static_cast<int>(w0);
      p_u8[nt][1] = static_cast<int>(w1);
      tile_sum = __dp4a(w0, 0x01010101u, __dp4a(w1, 0x01010101u, tile_sum));
    }
    tile_sum += __shfl_xor(tile_sum, 16);
    l_sum += static_cast<float>(tile_sum);

#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      ptx::rocm_int8v pv_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const ptx::rocm_int2v vb = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.v_t[dp * 16 + m_idx][nt * 16 + k_hi * 8]);
        pv_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb, false, p_u8[nt], pv_i32, false);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) o_acc[dp][i] += static_cast<float>(pv_i32[i]);
    }
#else
    ptx::rocm_int4v p_u8[4];
    unsigned int tile_sum = 0u;
    const float ref = kU8Shift - m_max;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const std::uint32_t u_lo = rocm_pack_u8_hw(
          rocm_fast_exp2(scores[nt][0] + ref), rocm_fast_exp2(scores[nt][1] + ref),
          rocm_fast_exp2(scores[nt][2] + ref), rocm_fast_exp2(scores[nt][3] + ref));
      const std::uint32_t u_hi = rocm_pack_u8_hw(
          rocm_fast_exp2(scores[nt][4] + ref), rocm_fast_exp2(scores[nt][5] + ref),
          rocm_fast_exp2(scores[nt][6] + ref), rocm_fast_exp2(scores[nt][7] + ref));
      tile_sum = __dp4a(u_lo, 0x01010101u, __dp4a(u_hi, 0x01010101u, tile_sum));
      const std::uint32_t p_lo = __shfl_xor(u_lo, 16);
      const std::uint32_t p_hi = __shfl_xor(u_hi, 16);
      const std::uint32_t ev_lo = k_hi ? p_lo : u_lo;
      const std::uint32_t od_lo = k_hi ? u_lo : p_lo;
      const std::uint32_t ev_hi = k_hi ? p_hi : u_hi;
      const std::uint32_t od_hi = k_hi ? u_hi : p_hi;
      const std::uint32_t t0 = __byte_perm(ev_lo, od_lo, 0x5140u);
      const std::uint32_t t1 = __byte_perm(ev_lo, od_lo, 0x7362u);
      const std::uint32_t t2 = __byte_perm(ev_hi, od_hi, 0x5140u);
      const std::uint32_t t3 = __byte_perm(ev_hi, od_hi, 0x7362u);
      p_u8[nt][0] = static_cast<int>(__byte_perm(t0, t2, 0x5410u));
      p_u8[nt][1] = static_cast<int>(__byte_perm(t0, t2, 0x7632u));
      p_u8[nt][2] = static_cast<int>(__byte_perm(t1, t3, 0x5410u));
      p_u8[nt][3] = static_cast<int>(__byte_perm(t1, t3, 0x7632u));
    }
    tile_sum += __shfl_xor(tile_sum, 16);
    l_sum += static_cast<float>(tile_sum);

#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      ptx::rocm_int8v pv_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const ptx::rocm_int4v vb = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.v_t[dp * 16 + m_idx][nt * 16]);
        pv_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vb, false, p_u8[nt], pv_i32, false);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) o_acc[dp][i] += static_cast<float>(pv_i32[i]);
    }
#endif
  };

  // 1. Routed exact key blocks (zero-spill scalar prefetch on gfx12; lean load on gfx11)
  const std::size_t tile_of_head = std::size_t(h) * pm.tiles + q_block;
  const int n_blocks = pm.key_count[tile_of_head];
  const std::uint16_t* my_keys = pm.keys + tile_of_head * pm.tiles;
  const std::size_t h_tiles = std::size_t(h) * pm.tiles;

#if defined(__gfx1201__) || defined(__gfx1200__)
  if (n_blocks > 0) {
    const int i0 = tid, i1 = tid + 128, i2 = tid + 256, i3 = tid + 384;
    const std::size_t b0 = h_tiles + my_keys[0];
    load_kv_tile(pm.k + b0 * tile_bytes, pm.v_t + b0 * tile_bytes, pm.k_scale + b0 * tile);

    for (int kb = 0; kb < n_blocks; ++kb) {
      const bool has_next = (kb + 1 < n_blocks);
      uint4 k0{}, k1{}, k2{}, k3{}, v0{}, v1{}, v2{}, v3{};
      float2 ks_pf{};
      if (has_next) {
        const std::size_t bn = h_tiles + my_keys[kb + 1];
        const std::int8_t* k_src = pm.k + bn * tile_bytes;
        const std::int8_t* v_src = pm.v_t + bn * tile_bytes;
        k0 = *reinterpret_cast<const uint4*>(k_src + i0 * 16);
        v0 = *reinterpret_cast<const uint4*>(v_src + i0 * 16);
        k1 = *reinterpret_cast<const uint4*>(k_src + i1 * 16);
        v1 = *reinterpret_cast<const uint4*>(v_src + i1 * 16);
        k2 = *reinterpret_cast<const uint4*>(k_src + i2 * 16);
        v2 = *reinterpret_cast<const uint4*>(v_src + i2 * 16);
        k3 = *reinterpret_cast<const uint4*>(k_src + i3 * 16);
        v3 = *reinterpret_cast<const uint4*>(v_src + i3 * 16);
        if (tid < 64) ks_pf = pm.k_scale[bn * tile + tid];
      }

      float scores[4][8];
      float tile_max = k_neg;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        ptx::rocm_int8v acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          const ptx::rocm_int2v kb_v = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.k[nt * 16 + m_idx][kk * 16 + k_hi * 8]);
          acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb_v, true, q_reg[kk], acc, false);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float2 ks = sm.ks[nt * 16 + k_hi * 8 + i];
          const float s = fmaf(static_cast<float>(acc[i]), q_sc * ks.x, ks.y);
          scores[nt][i] = s;
          tile_max = fmaxf(tile_max, s);
        }
      }
      tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));
      run_pv_u8(scores, tile_max, true);
      rocm_lds_barrier();
      if (has_next) {
        *reinterpret_cast<uint4*>(&sm.k[i0 >> 3][(i0 & 7) << 4]) = k0;
        *reinterpret_cast<uint4*>(&sm.v_t[i0 >> 2][(i0 & 3) << 4]) = v0;
        *reinterpret_cast<uint4*>(&sm.k[i1 >> 3][(i1 & 7) << 4]) = k1;
        *reinterpret_cast<uint4*>(&sm.v_t[i1 >> 2][(i1 & 3) << 4]) = v1;
        *reinterpret_cast<uint4*>(&sm.k[i2 >> 3][(i2 & 7) << 4]) = k2;
        *reinterpret_cast<uint4*>(&sm.v_t[i2 >> 2][(i2 & 3) << 4]) = v2;
        *reinterpret_cast<uint4*>(&sm.k[i3 >> 3][(i3 & 7) << 4]) = k3;
        *reinterpret_cast<uint4*>(&sm.v_t[i3 >> 2][(i3 & 3) << 4]) = v3;
        if (tid < 64) sm.ks[tid] = ks_pf;
        rocm_lds_barrier();
      }
    }
  }
#else
  for (int kb = 0; kb < n_blocks; ++kb) {
    const std::size_t b_id = h_tiles + my_keys[kb];
    load_kv_tile(pm.k + b_id * tile_bytes, pm.v_t + b_id * tile_bytes, pm.k_scale + b_id * tile);

    float scores[4][8];
    float tile_max = k_neg;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      ptx::rocm_int8v acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const ptx::rocm_int4v kb_v = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.k[nt * 16 + m_idx][kk * 16]);
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb_v, true, q_reg[kk], acc, false);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = nt * 16 + 2 * i + k_hi;
        const float2 ks = sm.ks[col];
        const float s = fmaf(static_cast<float>(acc[i]), q_sc * ks.x, ks.y);
        scores[nt][i] = s;
        tile_max = fmaxf(tile_max, s);
      }
    }
    tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));
    run_pv_u8(scores, tile_max, true);
    rocm_lds_barrier();
  }
#endif

  // 2. Unrouted summary blocks
  const int words = (pm.tiles + 31) >> 5;
  const std::uint32_t* my_bits = pm.unrouted + tile_of_head * words;
  const int groups = (pm.tiles + tile - 1) / tile;
  const std::size_t h_groups = std::size_t(h) * (pm.padded / tile);
  int group = next_summary_group(my_bits, 0, groups, pm.tiles, lane);
  while (group < groups) {
    const std::size_t g_off = std::size_t(h) * pm.padded + group * tile;
    load_kv_tile(pm.summary_k + g_off * head_dim, pm.summary_v + (h_groups + group) * tile_bytes, pm.summary_scale + g_off);

    const int sum_base = group * tile, word = group * 2;
    const std::uint32_t bits0 = __shfl_sync(0xffffffffu, lane == 0 ? my_bits[word] : 0u, 0);
    const std::uint32_t bits1 =
        __shfl_sync(0xffffffffu, (lane == 0 && sum_base + 32 < pm.tiles) ? my_bits[word + 1] : 0u, 0);

    float scores[4][8];
    float tile_max = k_neg;
    bool has_live = false;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      ptx::rocm_int8v acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
#if defined(__gfx1201__) || defined(__gfx1200__)
        const ptx::rocm_int2v kb_v = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.k[nt * 16 + m_idx][kk * 16 + k_hi * 8]);
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb_v, true, q_reg[kk], acc, false);
#else
        const ptx::rocm_int4v kb_v = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.k[nt * 16 + m_idx][kk * 16]);
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb_v, true, q_reg[kk], acc, false);
#endif
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = kGfx12 ? (nt * 16 + k_hi * 8 + i) : (nt * 16 + 2 * i + k_hi);
        const int local = key_of(col);
        const bool is_live = (sum_base + local) < pm.tiles && ((local < 32 ? bits0 : bits1) & (1u << (local & 31)));
        const float2 ks = sm.ks[col];
        const float s = is_live ? fmaf(static_cast<float>(acc[i]), q_sc * ks.x, ks.y) : k_neg;
        scores[nt][i] = s;
        if (s > k_masked) {
          has_live = true;
          tile_max = fmaxf(tile_max, s);
        }
      }
    }
    tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));
    has_live = has_live || __shfl_xor(int(has_live), 16);
    run_pv_u8(scores, tile_max, has_live);
    rocm_lds_barrier();
    group = next_summary_group(my_bits, group + 1, groups, pm.tiles, lane);
  }

  // 3. Store epilogue (128-bit vectorized stores)
  const int r = q_block * tile + warp * 16 + m_idx;
  if (r < pm.rows) {
    const int e = map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h);
    if (e < pm.queries) {
      const float inv_l = 1.0f / fmaxf(l_sum, 1e-30f);
      const float* vs_h = pm.v_scale + h * head_dim;
      __nv_bfloat16* dst = pm.out + (std::size_t(e) * pm.heads + h) * head_dim;
#if defined(__gfx1201__) || defined(__gfx1200__)
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        const int col0 = dp * 16 + k_hi * 8;
        __nv_bfloat162 out4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 vs = *reinterpret_cast<const float2*>(vs_h + col0 + 2 * i);
          out4[i] = __floats2bfloat162_rn(o_acc[dp][2 * i] * inv_l * vs.x, o_acc[dp][2 * i + 1] * inv_l * vs.y);
        }
        *reinterpret_cast<uint4*>(dst + col0) = *reinterpret_cast<const uint4*>(out4);
      }
#else
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        __nv_bfloat16 loc_bf[8], peer_bf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          loc_bf[i] = __float2bfloat16_rn(o_acc[dp][i] * inv_l * vs_h[dp * 16 + 2 * i + k_hi]);
        }
        std::uint32_t loc_u32[4], peer_u32[4];
        *reinterpret_cast<uint4*>(loc_u32) = *reinterpret_cast<const uint4*>(loc_bf);
#pragma unroll
        for (int j = 0; j < 4; ++j) peer_u32[j] = __shfl_xor(loc_u32[j], 16);
        *reinterpret_cast<uint4*>(peer_bf) = *reinterpret_cast<const uint4*>(peer_u32);
        __nv_bfloat16 out8[8];
        const int base = k_hi * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          out8[2 * i] = k_hi ? peer_bf[base + i] : loc_bf[base + i];
          out8[2 * i + 1] = k_hi ? loc_bf[base + i] : peer_bf[base + i];
        }
        *reinterpret_cast<uint4*>(dst + dp * 16 + k_hi * 8) = *reinterpret_cast<const uint4*>(out8);
      }
#endif
    }
  }
#else
  (void)pm;
#endif
}

__global__ void __launch_bounds__(256, 2) exact_dense_rocm_gfx12(const ExactParams pm) {
#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
#if defined(__gfx1201__) || defined(__gfx1200__)
  constexpr bool kGfx12 = true;
#else
  constexpr bool kGfx12 = false;
#endif
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_idx = lane & 15;
  const int k_hi = lane >> 4;
  const int h = int(blockIdx.y);
  const int row0 = pm.sink_first * tile + int(blockIdx.x) * 128;

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < 128; t += 256) {
      const int r = row0 + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  __shared__ RocmSparkSmem sm;

  const int q_row = min(row0 + warp * 16 + m_idx, pm.rows - 1);
  const std::int8_t* q_ptr = pm.q + (std::size_t(h) * pm.rows + q_row) * head_dim;
#if defined(__gfx1201__) || defined(__gfx1200__)
  ptx::rocm_int2v q_reg[8];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    q_reg[kk] = *reinterpret_cast<const ptx::rocm_int2v*>(q_ptr + kk * 16 + k_hi * 8);
  }
#else
  ptx::rocm_int4v q_reg[8];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    q_reg[kk] = *reinterpret_cast<const ptx::rocm_int4v*>(q_ptr + kk * 16);
  }
#endif
  const float q_sc = pm.q_scale[std::size_t(h) * pm.rows + q_row] * k_scale_log2;

  ptx::rocm_float8 o_acc[8];
#pragma unroll
  for (int dp = 0; dp < 8; ++dp) o_acc[dp] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_max = k_neg;
  float l_sum = 0.f;

  const std::size_t h_tiles = std::size_t(h) * pm.tiles;
  constexpr float kU8Shift = 7.99435344f;

  if (pm.tiles > 0) {
    const int i0 = tid, i1 = tid + 256;
#if defined(__gfx1201__) || defined(__gfx1200__)
    {
      const std::size_t b0 = h_tiles + (pm.tiles - 1);
      const std::int8_t* k_src = pm.k + b0 * tile_bytes;
      const std::int8_t* v_src = pm.v_t + b0 * tile_bytes;
      *reinterpret_cast<uint4*>(&sm.k[i0 >> 3][(i0 & 7) << 4]) = *reinterpret_cast<const uint4*>(k_src + i0 * 16);
      *reinterpret_cast<uint4*>(&sm.v_t[i0 >> 2][(i0 & 3) << 4]) = *reinterpret_cast<const uint4*>(v_src + i0 * 16);
      *reinterpret_cast<uint4*>(&sm.k[i1 >> 3][(i1 & 7) << 4]) = *reinterpret_cast<const uint4*>(k_src + i1 * 16);
      *reinterpret_cast<uint4*>(&sm.v_t[i1 >> 2][(i1 & 3) << 4]) = *reinterpret_cast<const uint4*>(v_src + i1 * 16);
      if (tid < 64) sm.ks[tid] = pm.k_scale[b0 * tile + tid];
      rocm_lds_barrier();
    }

    for (int kb = pm.tiles - 1; kb >= 0; --kb) {
      const bool has_next = (kb > 0);
      uint4 k0{}, k1{}, v0{}, v1{};
      float2 ks_pf{};
      if (has_next) {
        const std::size_t bn = h_tiles + (kb - 1);
        const std::int8_t* k_src = pm.k + bn * tile_bytes;
        const std::int8_t* v_src = pm.v_t + bn * tile_bytes;
        k0 = *reinterpret_cast<const uint4*>(k_src + i0 * 16);
        v0 = *reinterpret_cast<const uint4*>(v_src + i0 * 16);
        k1 = *reinterpret_cast<const uint4*>(k_src + i1 * 16);
        v1 = *reinterpret_cast<const uint4*>(v_src + i1 * 16);
        if (tid < 64) ks_pf = pm.k_scale[bn * tile + tid];
      }

      float scores[4][8];
      float tile_max = k_neg;
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        ptx::rocm_int8v acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        ptx::rocm_int8v acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          const ptx::rocm_int2v kb0 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.k[(nt + 0) * 16 + m_idx][kk * 16 + k_hi * 8]);
          const ptx::rocm_int2v kb1 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.k[(nt + 1) * 16 + m_idx][kk * 16 + k_hi * 8]);
          acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb0, true, q_reg[kk], acc0, false);
          acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, kb1, true, q_reg[kk], acc1, false);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float2 ks0 = sm.ks[(nt + 0) * 16 + k_hi * 8 + i];
          const float s0 = fmaf(static_cast<float>(acc0[i]), q_sc * ks0.x, ks0.y);
          scores[nt + 0][i] = s0;
          tile_max = fmaxf(tile_max, s0);
          const float2 ks1 = sm.ks[(nt + 1) * 16 + k_hi * 8 + i];
          const float s1 = fmaf(static_cast<float>(acc1[i]), q_sc * ks1.x, ks1.y);
          scores[nt + 1][i] = s1;
          tile_max = fmaxf(tile_max, s1);
        }
      }
      tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));

      if (__any_sync(0xffffffffu, tile_max > m_max + pm.pv_tau)) {
        if (tile_max > m_max) {
          const float alpha = (m_max > k_masked) ? rocm_fast_exp2(m_max - tile_max) : 0.f;
          m_max = tile_max;
          l_sum *= alpha;
#pragma unroll
          for (int dp = 0; dp < 8; ++dp) {
#pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dp][i] *= alpha;
          }
        }
        ptx::rocm_int2v p_u8[4];
        unsigned int tile_sum = 0u;
        const float ref = kU8Shift - m_max;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const std::uint32_t u0 = rocm_pack_u8_hw(
              rocm_fast_exp2(scores[nt][0] + ref), rocm_fast_exp2(scores[nt][1] + ref),
              rocm_fast_exp2(scores[nt][2] + ref), rocm_fast_exp2(scores[nt][3] + ref));
          const std::uint32_t u1 = rocm_pack_u8_hw(
              rocm_fast_exp2(scores[nt][4] + ref), rocm_fast_exp2(scores[nt][5] + ref),
              rocm_fast_exp2(scores[nt][6] + ref), rocm_fast_exp2(scores[nt][7] + ref));
          const std::uint32_t u_peer = __shfl_xor(k_hi ? u0 : u1, 16);
          const std::uint32_t lo = k_hi ? u_peer : u0;
          const std::uint32_t hi = k_hi ? u1 : u_peer;
          const std::uint32_t w0 = __byte_perm(lo, hi, 0x5410u);
          const std::uint32_t w1 = __byte_perm(lo, hi, 0x7632u);
          p_u8[nt][0] = static_cast<int>(w0);
          p_u8[nt][1] = static_cast<int>(w1);
          tile_sum = __dp4a(w0, 0x01010101u, __dp4a(w1, 0x01010101u, tile_sum));
        }
        tile_sum += __shfl_xor(tile_sum, 16);
        l_sum += static_cast<float>(tile_sum);

#pragma unroll
        for (int dp = 0; dp < 8; dp += 2) {
          ptx::rocm_int8v pv0 = {0, 0, 0, 0, 0, 0, 0, 0};
          ptx::rocm_int8v pv1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const ptx::rocm_int2v vb0 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.v_t[(dp + 0) * 16 + m_idx][nt * 16 + k_hi * 8]);
            const ptx::rocm_int2v vb1 = *reinterpret_cast<const ptx::rocm_int2v*>(&sm.v_t[(dp + 1) * 16 + m_idx][nt * 16 + k_hi * 8]);
            pv0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb0, false, p_u8[nt], pv0, false);
            pv1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vb1, false, p_u8[nt], pv1, false);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            o_acc[dp + 0][i] += static_cast<float>(pv0[i]);
            o_acc[dp + 1][i] += static_cast<float>(pv1[i]);
          }
        }
      }
      rocm_lds_barrier();
      if (has_next) {
        *reinterpret_cast<uint4*>(&sm.k[i0 >> 3][(i0 & 7) << 4]) = k0;
        *reinterpret_cast<uint4*>(&sm.v_t[i0 >> 2][(i0 & 3) << 4]) = v0;
        *reinterpret_cast<uint4*>(&sm.k[i1 >> 3][(i1 & 7) << 4]) = k1;
        *reinterpret_cast<uint4*>(&sm.v_t[i1 >> 2][(i1 & 3) << 4]) = v1;
        if (tid < 64) sm.ks[tid] = ks_pf;
        rocm_lds_barrier();
      }
    }
#else
    for (int kb = pm.tiles - 1; kb >= 0; --kb) {
      const std::size_t b_id = h_tiles + kb;
      const std::int8_t* k_src = pm.k + b_id * tile_bytes;
      const std::int8_t* v_src = pm.v_t + b_id * tile_bytes;
      *reinterpret_cast<uint4*>(&sm.k[i0 >> 3][(i0 & 7) << 4]) = *reinterpret_cast<const uint4*>(k_src + i0 * 16);
      *reinterpret_cast<uint4*>(&sm.v_t[i0 >> 2][(i0 & 3) << 4]) = *reinterpret_cast<const uint4*>(v_src + i0 * 16);
      *reinterpret_cast<uint4*>(&sm.k[i1 >> 3][(i1 & 7) << 4]) = *reinterpret_cast<const uint4*>(k_src + i1 * 16);
      *reinterpret_cast<uint4*>(&sm.v_t[i1 >> 2][(i1 & 3) << 4]) = *reinterpret_cast<const uint4*>(v_src + i1 * 16);
      if (tid < 64) sm.ks[tid] = pm.k_scale[b_id * tile + tid];
      rocm_lds_barrier();

      float scores[4][8];
      float tile_max = k_neg;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        ptx::rocm_int8v acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
          const ptx::rocm_int4v kb_v = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.k[nt * 16 + m_idx][kk * 16]);
          acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kb_v, true, q_reg[kk], acc, false);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = nt * 16 + 2 * i + k_hi;
          const float2 ks = sm.ks[col];
          const float s = fmaf(static_cast<float>(acc[i]), q_sc * ks.x, ks.y);
          scores[nt][i] = s;
          tile_max = fmaxf(tile_max, s);
        }
      }
      tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16));

      if (__any_sync(0xffffffffu, tile_max > m_max + pm.pv_tau)) {
        if (tile_max > m_max) {
          const float alpha = (m_max > k_masked) ? rocm_fast_exp2(m_max - tile_max) : 0.f;
          m_max = tile_max;
          l_sum *= alpha;
#pragma unroll
          for (int dp = 0; dp < 8; ++dp) {
#pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[dp][i] *= alpha;
          }
        }
        ptx::rocm_int4v p_u8[4];
        unsigned int tile_sum = 0u;
        const float ref = kU8Shift - m_max;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const std::uint32_t u_lo = rocm_pack_u8_hw(
              rocm_fast_exp2(scores[nt][0] + ref), rocm_fast_exp2(scores[nt][1] + ref),
              rocm_fast_exp2(scores[nt][2] + ref), rocm_fast_exp2(scores[nt][3] + ref));
          const std::uint32_t u_hi = rocm_pack_u8_hw(
              rocm_fast_exp2(scores[nt][4] + ref), rocm_fast_exp2(scores[nt][5] + ref),
              rocm_fast_exp2(scores[nt][6] + ref), rocm_fast_exp2(scores[nt][7] + ref));
          tile_sum = __dp4a(u_lo, 0x01010101u, __dp4a(u_hi, 0x01010101u, tile_sum));
          const std::uint32_t p_lo = __shfl_xor(u_lo, 16);
          const std::uint32_t p_hi = __shfl_xor(u_hi, 16);
          const std::uint32_t ev_lo = k_hi ? p_lo : u_lo;
          const std::uint32_t od_lo = k_hi ? u_lo : p_lo;
          const std::uint32_t ev_hi = k_hi ? p_hi : u_hi;
          const std::uint32_t od_hi = k_hi ? u_hi : p_hi;
          const std::uint32_t t0 = __byte_perm(ev_lo, od_lo, 0x5140u);
          const std::uint32_t t1 = __byte_perm(ev_lo, od_lo, 0x7362u);
          const std::uint32_t t2 = __byte_perm(ev_hi, od_hi, 0x5140u);
          const std::uint32_t t3 = __byte_perm(ev_hi, od_hi, 0x7362u);
          p_u8[nt][0] = static_cast<int>(__byte_perm(t0, t2, 0x5410u));
          p_u8[nt][1] = static_cast<int>(__byte_perm(t0, t2, 0x7632u));
          p_u8[nt][2] = static_cast<int>(__byte_perm(t1, t3, 0x5410u));
          p_u8[nt][3] = static_cast<int>(__byte_perm(t1, t3, 0x7632u));
        }
        tile_sum += __shfl_xor(tile_sum, 16);
        l_sum += static_cast<float>(tile_sum);

#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
          ptx::rocm_int8v pv_i32 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const ptx::rocm_int4v vb = *reinterpret_cast<const ptx::rocm_int4v*>(&sm.v_t[dp * 16 + m_idx][nt * 16]);
            pv_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vb, false, p_u8[nt], pv_i32, false);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) o_acc[dp][i] += static_cast<float>(pv_i32[i]);
        }
      }
      rocm_lds_barrier();
    }
#endif
  }

  const int r = row0 + warp * 16 + m_idx;
  if (r < pm.rows) {
    const int e = map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h);
    if (e < pm.queries) {
      const float inv_l = 1.0f / fmaxf(l_sum, 1e-30f);
      const float* vs_h = pm.v_scale + h * head_dim;
      __nv_bfloat16* dst = pm.out + (std::size_t(e) * pm.heads + h) * head_dim;
#if defined(__gfx1201__) || defined(__gfx1200__)
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        const int col0 = dp * 16 + k_hi * 8;
        __nv_bfloat162 out4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 vs = *reinterpret_cast<const float2*>(vs_h + col0 + 2 * i);
          out4[i] = __floats2bfloat162_rn(o_acc[dp][2 * i] * inv_l * vs.x, o_acc[dp][2 * i + 1] * inv_l * vs.y);
        }
        *reinterpret_cast<uint4*>(dst + col0) = *reinterpret_cast<const uint4*>(out4);
      }
#else
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        __nv_bfloat16 loc_bf[8], peer_bf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          loc_bf[i] = __float2bfloat16_rn(o_acc[dp][i] * inv_l * vs_h[dp * 16 + 2 * i + k_hi]);
        }
        std::uint32_t loc_u32[4], peer_u32[4];
        *reinterpret_cast<uint4*>(loc_u32) = *reinterpret_cast<const uint4*>(loc_bf);
#pragma unroll
        for (int j = 0; j < 4; ++j) peer_u32[j] = __shfl_xor(loc_u32[j], 16);
        *reinterpret_cast<uint4*>(peer_bf) = *reinterpret_cast<const uint4*>(peer_u32);
        __nv_bfloat16 out8[8];
        const int base = k_hi * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          out8[2 * i] = k_hi ? peer_bf[base + i] : loc_bf[base + i];
          out8[2 * i + 1] = k_hi ? loc_bf[base + i] : peer_bf[base + i];
        }
        *reinterpret_cast<uint4*>(dst + dp * 16 + k_hi * 8) = *reinterpret_cast<const uint4*>(out8);
      }
#endif
    }
  }
#else
  (void)pm;
#endif
}

bool spark_is_gfx12_device() {
  static int cached = -1;
  if (cached >= 0) return cached == 1;
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess) return false;
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
  cached = (prop.major == 12 || prop.major == 11) ? 1 : 0;
  return cached == 1;
}

#endif

template <bool use_fp8>
void dispatch(const Dims& dims, const Buffers& b, const ExactParams& pm, bool v_already_fp8, cudaStream_t stream) {
  if constexpr (use_fp8) {
    if (!v_already_fp8) {
      const std::size_t v_u4 = std::size_t(dims.heads) * dims.tiles * tile_bytes / 16;
      const std::size_t sv_u4 = std::size_t(dims.heads) * (dims.padded / tile) * tile_bytes / 16;
      const int grid_v = int(std::min<std::size_t>((v_u4 + 255) / 256, 65535));
      const int grid_sv = int(std::min<std::size_t>((sv_u4 + 255) / 256, 65535));
      if (v_u4 > 0) {
        convert_v_to_e4m3<<<grid_v, 256, 0, stream>>>(b.v_t, v_u4);
        CUDA_CHECK(cudaGetLastError());
      }
      if (sv_u4 > 0) {
        convert_v_to_e4m3<<<grid_sv, 256, 0, stream>>>(b.summary_v, sv_u4);
        CUDA_CHECK(cudaGetLastError());
      }
    }
  }
  const int dense_rows = dims.rows - dims.sink_first * tile;
  if (dense_rows > 0) {
#if defined(TELA_ROCM)
    if constexpr (!use_fp8) {
      if (spark_is_gfx12_device()) {
        exact_dense_rocm_gfx12<<<dim3(div_up(dense_rows, 128), dims.heads), 256, 0, stream>>>(pm);
        CUDA_CHECK(cudaGetLastError());
      } else {
        constexpr int d_warps = 8;
        constexpr int dense_smem = 2 * (2 * tile_bytes + tile * 8) + d_warps * 16 * int(sizeof(float));
        exact_dense_kernel<use_fp8, d_warps><<<dim3(div_up(dense_rows, d_warps * 16), dims.heads), d_warps * 32, dense_smem, stream>>>(pm);
        CUDA_CHECK(cudaGetLastError());
      }
    } else
#endif
    {
      constexpr int d_warps = 8;
      constexpr int dense_smem = 2 * (2 * tile_bytes + tile * 8) + d_warps * 16 * int(sizeof(float));
      exact_dense_kernel<use_fp8, d_warps><<<dim3(div_up(dense_rows, d_warps * 16), dims.heads), d_warps * 32, dense_smem, stream>>>(pm);
      CUDA_CHECK(cudaGetLastError());
    }
  }
  if (dims.sink_first > 0) {
#if defined(TELA_ROCM)
    if constexpr (!use_fp8) {
      if (spark_is_gfx12_device()) {
        exact_sparse_rocm_gfx12<<<dim3(dims.sink_first, dims.heads), 128, 0, stream>>>(pm);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    }
#endif
    exact_sparse_kernel<use_fp8, 2><<<dim3(dims.sink_first, dims.heads), threads, 0, stream>>>(pm);
    CUDA_CHECK(cudaGetLastError());
  }
}

}

#if !defined(H3_HAVE_SM120_ARCH)
void run_spark_fp4_120a(const Source&, const Dims&, const std::int32_t*, const std::int32_t*, const std::int32_t*,
                        const Buffers&, __nv_bfloat16*, Fp4PvMode, cudaStream_t) {
  throw std::runtime_error("mma_fp4 Spark requires a build with Blackwell sm_120/sm_121 support");
}
void run_exact_fp4_from_int8_120a(const Dims&, const std::int32_t*, const std::int32_t*, const Buffers&, __nv_bfloat16*,
                                  Fp4PvMode, cudaStream_t, bool) {
  throw std::runtime_error("mma_fp4 Spark requires a build with Blackwell sm_120/sm_121 support");
}
#endif

void run_exact(const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* order, const Buffers& b,
               __nv_bfloat16* out, Path path, cudaStream_t stream, bool v_already_fp8) {
  if (path == Path::mma_fp4) {
    run_exact_fp4_from_int8_120a(dims, query_permutation, order, b, out, k_default_fp4_pv_mode, stream, v_already_fp8);
    return;
  }
  const bool use_fp8 = (path == Path::mma_fp8) && ptx::device_has_fp8();
  const ExactParams pm{b.q, b.q_scale, b.k, b.k_scale, b.v_t, b.v_scale, b.keys, b.key_count,
                       b.summary_k, b.summary_scale, b.summary_v, b.unrouted, query_permutation, order,
                       out, dims.video_tokens, dims.queries, dims.rows, dims.heads, dims.tiles, dims.padded, dims.sink_first,
                       k_pv_tau};
  if (use_fp8) {
    dispatch<true>(dims, b, pm, v_already_fp8, stream);
  } else {
    dispatch<false>(dims, b, pm, false, stream);
  }
}

}
