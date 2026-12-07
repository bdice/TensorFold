// Flash Next CUDA DFlash2 (Qwen4-35B-A3B): norms, grouped dynamic conv, NeoX RoPE, causal sliding GQA, top-16, selector walk.
#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>

#include "common/reduce.cuh"

namespace {
constexpr int QH = 16;
constexpr int KVH = 2;
constexpr int GW = 4;      // Q heads per warp in attend (4 groups x 4 = 16 Q heads)
constexpr int HD = 128;
constexpr int CHUNK = 128;
constexpr int PART = 132;
constexpr int TOPK = 16;
constexpr int TK_WG = 32;
constexpr int RANK = 256;

__device__ __forceinline__ float bf(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }
__device__ __forceinline__ uint16_t rb(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float rbf(float x) { return bf(rb(x)); }
using tf_common::warp_sum;

struct V4 { float x, y, z, w; };
__device__ __forceinline__ V4 load4(const uint16_t* p) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  return {bf((uint16_t)raw.x), bf((uint16_t)(raw.x >> 16)), bf((uint16_t)raw.y), bf((uint16_t)(raw.y >> 16))};
}
__device__ __forceinline__ void store4(uint16_t* p, V4 v) {
  const uint2 raw = {(uint32_t)rb(v.x) | ((uint32_t)rb(v.y) << 16), (uint32_t)rb(v.z) | ((uint32_t)rb(v.w) << 16)};
  *reinterpret_cast<uint2*>(p) = raw;
}
__device__ __forceinline__ V4 fma4(V4 a, float b, V4 c) {
  return {__fmaf_rn(a.x, b, c.x), __fmaf_rn(a.y, b, c.y), __fmaf_rn(a.z, b, c.z), __fmaf_rn(a.w, b, c.w)};
}
__device__ __forceinline__ bool beats(float a, uint32_t ia, float b, uint32_t ib) {
  return a > b || (a == b && ia < ib);
}
__device__ __forceinline__ float score_logit(uint16_t raw, float mult, float softcap) {
  if ((raw & 0x7f80u) == 0x7f80u && (raw & 0x007fu) != 0) return -CUDART_INF_F;
  float v = bf(raw);
  if (mult != 1.0f) v = rbf(v * mult);
  if (softcap > 0.0f) v = rbf(tanhf(v / softcap) * softcap);
  return isnan(v) ? -CUDART_INF_F : v;
}

struct AttendArgs {
  uint32_t rows;
  uint32_t anchor;
  uint32_t first;
  uint32_t nctx;
  uint32_t keys;
  uint32_t window;
  uint32_t ring;
  uint32_t chunks;
  uint32_t causal;
  float scale;
};

__device__ void head_norm_rope(const uint16_t* src, const uint16_t* weight, const float* inv_freq,
                               uint32_t pos, float eps, uint16_t* dst, float* nrm) {
  const int lane = threadIdx.x;
  float v[4], sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = bf(src[lane + 32 * j]);
    sum = __fmaf_rn(v[j], v[j], sum);
  }
  const float inv = rsqrtf(warp_sum(sum) / 128.f + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    nrm[d] = rbf(bf(weight[d]) * rbf(v[j] * inv));
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    const int i = d & 63;
    const float angle = (float)pos * inv_freq[i];
    const float c = rbf(cosf(angle)), s = rbf(sinf(angle));
    const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
    dst[d] = rb(rbf(nrm[d] * c) + rbf(rot * s));
  }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256) fn_df2_embed_bf16(
    const uint16_t* __restrict__ table, uint16_t* __restrict__ out,
    uint32_t anchor, uint32_t mask_id, uint32_t rows, uint32_t hidden) {
  const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y;
  if (r >= rows || ch >= hidden) return;
  const uint32_t tok = (r == 0) ? anchor : mask_id;
  out[(size_t)r * hidden + ch] = table[(size_t)tok * hidden + ch];
}

extern "C" __global__ void __launch_bounds__(256) fn_df2_embed_q4(
    const uint32_t* __restrict__ w, const uint16_t* __restrict__ s, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out, uint32_t anchor, uint32_t mask_id, uint32_t rows, uint32_t hidden) {
  const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y;
  if (r >= rows || ch >= hidden) return;
  const uint32_t tok = (r == 0) ? anchor : mask_id;
  const size_t idx = (size_t)tok * hidden + ch;
  const uint32_t q = (w[idx >> 3] >> ((ch & 7u) * 4u)) & 0xFu;
  const size_t g = idx >> 5;
  out[(size_t)r * hidden + ch] = rb((float)q * bf(s[g]) + bf(b[g]));
}

extern "C" __global__ void __launch_bounds__(256) fn_df2_rmsnorm(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, uint16_t* __restrict__ out,
    uint32_t rows, uint32_t hidden, float eps) {
  __shared__ float part[8];
  const uint32_t row = blockIdx.x;
  const int t = threadIdx.x;
  if (row >= rows) return;
  const uint16_t* xr = x + (size_t)row * hidden;
  float sum = 0.f;
  for (uint32_t i = t; i < hidden; i += 256) {
    const float v = bf(xr[i]);
    sum = __fmaf_rn(v, v, sum);
  }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)hidden + eps);
  uint16_t* dst = out + (size_t)row * hidden;
  for (uint32_t i = t; i < hidden; i += 256) dst[i] = rb(bf(w[i]) * rbf(bf(xr[i]) * inv));
}

extern "C" __global__ void __launch_bounds__(256) fn_df2_add_rmsnorm(
    uint16_t* __restrict__ resid, const uint16_t* __restrict__ delta, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, uint32_t rows, uint32_t hidden, float eps) {
  __shared__ float part[8];
  const uint32_t row = blockIdx.x;
  const int t = threadIdx.x;
  if (row >= rows) return;
  uint16_t* rr = resid + (size_t)row * hidden;
  const uint16_t* dr = delta + (size_t)row * hidden;
  float sum = 0.f;
  for (uint32_t i = t; i < hidden; i += 256) {
    const uint16_t nv = rb(bf(rr[i]) + bf(dr[i]));
    rr[i] = nv;
    const float v = bf(nv);
    sum = __fmaf_rn(v, v, sum);
  }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)hidden + eps);
  uint16_t* dst = out + (size_t)row * hidden;
  for (uint32_t i = t; i < hidden; i += 256) dst[i] = rb(bf(w[i]) * rbf(bf(rr[i]) * inv));
}

extern "C" __global__ void __launch_bounds__(256) fn_df2_conv(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn, const uint16_t* __restrict__ base,
    uint16_t* __restrict__ out, uint32_t rows, uint32_t hidden, uint32_t groups, uint32_t which) {
  const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y;
  if (r >= rows || ch >= hidden) return;
  const uint32_t g = ch / (hidden / groups);
  const uint16_t* dw = dyn + ((size_t)r * 4 + which * 2) * groups;
  const uint16_t* bw = base + (size_t)(which * 2) * hidden;
  const float x0 = bf(x[(size_t)r * hidden + ch]);
  float y = rbf(rbf(x0 * bf(bw[ch])) + rbf(x0 * bf(dw[g])));
  if (r > 0) {
    const float x1 = bf(x[(size_t)(r - 1) * hidden + ch]);
    y = rbf(y + rbf(x1 * bf(bw[hidden + ch])));
    y = rbf(y + rbf(x1 * bf(dw[groups + g])));
  }
  out[(size_t)r * hidden + ch] = rb(y);
}

extern "C" __global__ void __launch_bounds__(32) fn_df2_ctx_kv(
    const uint16_t* __restrict__ kv_raw, const uint16_t* __restrict__ k_norm, const float* __restrict__ inv_freq,
    uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
    uint32_t rows, uint32_t pos0, uint32_t ring, float eps) {
  __shared__ float nrm[128];
  const int head = blockIdx.x;
  const uint32_t row = blockIdx.y;
  if (head >= KVH || row >= rows) return;
  const uint32_t pos = pos0 + row;
  const uint32_t slot = pos % ring;
  const size_t raw_base = (size_t)row * (2 * KVH * HD);
  const uint16_t* k_src = kv_raw + raw_base + head * HD;
  const uint16_t* v_src = kv_raw + raw_base + KVH * HD + head * HD;
  const size_t dst_off = ((size_t)slot * KVH + head) * HD;
  head_norm_rope(k_src, k_norm, inv_freq, pos, eps, k_ring + dst_off, nrm);
  uint16_t* vd = v_ring + dst_off;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = v_src[threadIdx.x + 32 * j];
}

extern "C" __global__ void __launch_bounds__(32) fn_df2_block_qkv(
    const uint16_t* __restrict__ qkv_raw, const uint16_t* __restrict__ q_norm, const uint16_t* __restrict__ k_norm,
    const float* __restrict__ inv_freq, uint16_t* __restrict__ q_out, uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out, uint32_t rows, uint32_t pos0, float eps) {
  __shared__ float nrm[128];
  const int unit = blockIdx.x;
  const uint32_t row = blockIdx.y;
  if (unit >= QH + KVH || row >= rows) return;
  const uint32_t pos = pos0 + row;
  const size_t raw_base = (size_t)row * ((QH + 2 * KVH) * HD);
  if (unit < QH) {
    head_norm_rope(qkv_raw + raw_base + unit * HD, q_norm, inv_freq, pos, eps,
                   q_out + ((size_t)row * QH + unit) * HD, nrm);
    return;
  }
  const int head = unit - QH;
  const uint16_t* k_src = qkv_raw + raw_base + (QH + head) * HD;
  const uint16_t* v_src = qkv_raw + raw_base + (QH + KVH + head) * HD;
  const size_t dst_off = ((size_t)row * KVH + head) * HD;
  head_norm_rope(k_src, k_norm, inv_freq, pos, eps, k_out + dst_off, nrm);
  uint16_t* vd = v_out + dst_off;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = v_src[threadIdx.x + 32 * j];
}

extern "C" __global__ void __launch_bounds__(32) fn_df2_attend(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kb, const uint16_t* __restrict__ vb,
    const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
    AttendArgs a, float* __restrict__ part) {
  const int grp = blockIdx.x;  // 0..3 (4 groups of 4 Q heads)
  const uint32_t row = blockIdx.y;
  const uint32_t chunk = blockIdx.z;
  const int lane = threadIdx.x;
  if (grp >= 4 || row >= a.rows || chunk * CHUNK >= a.keys) return;
  const int kh = grp >> 1;
  const int q_base = grp * GW;
  const uint32_t qpos = a.anchor + row;
  const uint16_t* qr = q + ((size_t)row * QH + q_base) * HD;

  V4 out[GW];
  float maximum[GW], total[GW];
#pragma unroll
  for (int g = 0; g < GW; ++g) {
    maximum[g] = -CUDART_INF_F;
    total[g] = 0.f;
    out[g] = {0.f, 0.f, 0.f, 0.f};
  }
  const uint32_t first_k = chunk * CHUNK;
  const uint32_t last_k = min(a.keys, first_k + CHUNK);
  for (uint32_t base = first_k; base < last_k; base += 32) {
    const uint32_t key = base + lane;
    const bool in_range = key < last_k;
    const bool is_ctx = key < a.nctx;
    bool live = false;
    if (in_range) {
      if (is_ctx) {
        const uint32_t kpos = a.first + key;
        live = (qpos >= kpos) && ((qpos - kpos) < a.window);
      } else {
        const uint32_t bi = key - a.nctx;
        live = (a.causal == 0) || (bi <= row);
      }
    }
    float dot[GW] = {0.f, 0.f, 0.f, 0.f};
    uint32_t row_off = 0;
    if (in_range) {
      const uint32_t krow = is_ctx ? ((a.first + key) % a.ring) : (key - a.nctx);
      row_off = (krow * KVH + kh) * HD;
      const uint16_t* kp = (is_ctx ? k_ring : kb) + row_off;
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const V4 kv = load4(kp + d * 4);
#pragma unroll
        for (int g = 0; g < GW; ++g) {
          const V4 qv = load4(qr + (g * 32 + d) * 4);
          dot[g] = __fmaf_rn(qv.w, kv.w, __fmaf_rn(qv.z, kv.z, __fmaf_rn(qv.y, kv.y, __fmaf_rn(qv.x, kv.x, dot[g]))));
        }
      }
    }
    float p[GW];
#pragma unroll
    for (int g = 0; g < GW; ++g) {
      const float score = live ? dot[g] * a.scale : -CUDART_INF_F;
      const bool nan = isnan(maximum[g]) || __any_sync(0xffffffffu, isnan(score));
      float mx = score;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      const float next = nan ? CUDART_NAN_F : fmaxf(maximum[g], mx);
      const float old_w = (maximum[g] == -CUDART_INF_F || next == -CUDART_INF_F) ? 0.f : expf(maximum[g] - next);
      p[g] = live ? expf(score - next) : 0.f;
      total[g] = __fmaf_rn(total[g], old_w, warp_sum(p[g]));
      out[g].x *= old_w; out[g].y *= old_w; out[g].z *= old_w; out[g].w *= old_w;
      maximum[g] = next;
    }
    const uint32_t count = min(32u, last_k - base);
    for (uint32_t j = 0; j < count; ++j) {
      const bool seen = __shfl_sync(0xffffffffu, (int)live, j) != 0;
      const uint32_t off = __shfl_sync(0xffffffffu, row_off, j);
      const uint16_t* vp = (base + j < a.nctx ? v_ring : vb) + off;
      const V4 x = seen ? load4(vp + lane * 4) : V4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = 0; g < GW; ++g) {
        const float weight = __shfl_sync(0xffffffffu, p[g], j);
        out[g] = {__fmaf_rn(weight, x.x, out[g].x), __fmaf_rn(weight, x.y, out[g].y),
                  __fmaf_rn(weight, x.z, out[g].z), __fmaf_rn(weight, x.w, out[g].w)};
      }
    }
  }
#pragma unroll
  for (int g = 0; g < GW; ++g) {
    float* o = part + (((size_t)row * QH + (q_base + g)) * a.chunks + chunk) * PART;
    *reinterpret_cast<float4*>(o + lane * 4) = make_float4(out[g].x, out[g].y, out[g].z, out[g].w);
    if (lane == 0) {
      o[HD] = maximum[g];
      o[HD + 1] = total[g];
    }
  }
}

extern "C" __global__ void __launch_bounds__(32) fn_df2_attend_merge(
    const float* __restrict__ part, uint32_t rows, uint32_t chunks, uint16_t* __restrict__ out) {
  const int head = blockIdx.x;
  const uint32_t row = blockIdx.y;
  const int lane = threadIdx.x;
  if (head >= QH || row >= rows) return;
  const float* first = part + ((size_t)row * QH + head) * chunks * PART;
  float maximum = -CUDART_INF_F;
  for (uint32_t c = 0; c < chunks; ++c) {
    const float v = first[c * PART + HD];
    maximum = (isnan(v) || isnan(maximum)) ? CUDART_NAN_F : fmaxf(maximum, v);
  }
  V4 acc = {0.f, 0.f, 0.f, 0.f};
  float total = 0.f;
  for (uint32_t c = 0; c < chunks; ++c) {
    const float* p = first + c * PART;
    if (p[HD] == -CUDART_INF_F) continue;
    const float w = expf(p[HD] - maximum);
    total = __fmaf_rn(p[HD + 1], w, total);
    const float4 v = *reinterpret_cast<const float4*>(p + lane * 4);
    acc = fma4({v.x, v.y, v.z, v.w}, w, acc);
  }
  const size_t qi = ((size_t)row * QH + head) * HD + lane * 4;
  if (total == 0.f) store4(out + qi, {0.f, 0.f, 0.f, 0.f});
  else store4(out + qi, {acc.x / total, acc.y / total, acc.z / total, acc.w / total});
}

extern "C" __global__ void __launch_bounds__(256) fn_df2_silu_mul(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ out, uint32_t rows, uint32_t inter) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y;
  if (r >= rows || c >= inter) return;
  const float g = bf(gu[(size_t)r * 2 * inter + c]);
  const float u = bf(gu[(size_t)r * 2 * inter + inter + c]);
  const float e = expf(-fabsf(g)), y = 1.f / (1.f + e);
  const float s = g < 0.f ? e * y : y;
  out[(size_t)r * inter + c] = rb(rbf(g * s) * u);
}

extern "C" __global__ void __launch_bounds__(256) fn_df2_topk16_s1(
    const uint16_t* __restrict__ logits, uint32_t rows, uint32_t vocab, float mult, float softcap,
    float* __restrict__ pv, uint32_t* __restrict__ pi) {
  __shared__ float hv[256];
  __shared__ uint32_t hi[256];
  __shared__ int ht[256];
  const uint32_t w = blockIdx.x;
  const uint32_t row = blockIdx.y;
  const int t = threadIdx.x;
  if (w >= TK_WG || row >= rows) return;
  const uint32_t per = (vocab + TK_WG - 1) / TK_WG;
  const uint32_t lo = w * per;
  const uint32_t hi_tok = min(vocab, lo + per);
  const uint16_t* x = logits + (size_t)row * vocab;

  float v[TOPK];
  uint32_t id[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    v[k] = -CUDART_INF_F;
    id[k] = 0xffffffffu;
  }
  for (uint32_t tok = lo + t; tok < hi_tok; tok += 256) {
    const float sc = score_logit(x[tok], mult, softcap);
    if (!beats(sc, tok, v[TOPK - 1], id[TOPK - 1])) continue;
    int k = TOPK - 1;
    while (k > 0 && beats(sc, tok, v[k - 1], id[k - 1])) {
      v[k] = v[k - 1];
      id[k] = id[k - 1];
      --k;
    }
    v[k] = sc;
    id[k] = tok;
  }
  int ptr = 0;
  for (int pick = 0; pick < TOPK; ++pick) {
    hv[t] = (ptr < TOPK) ? v[ptr] : -CUDART_INF_F;
    hi[t] = (ptr < TOPK) ? id[ptr] : 0xffffffffu;
    ht[t] = t;
    __syncthreads();
#pragma unroll
    for (int o = 128; o > 0; o >>= 1) {
      if (t < o && beats(hv[t + o], hi[t + o], hv[t], hi[t])) {
        hv[t] = hv[t + o];
        hi[t] = hi[t + o];
        ht[t] = ht[t + o];
      }
      __syncthreads();
    }
    if (t == 0) {
      pv[((size_t)row * TK_WG + w) * TOPK + pick] = hv[0];
      pi[((size_t)row * TK_WG + w) * TOPK + pick] = hi[0];
    }
    const int won = ht[0];
    __syncthreads();
    if (t == won) ++ptr;
  }
}

extern "C" __global__ void __launch_bounds__(256) fn_df2_topk16_s2(
    const float* __restrict__ pv, const uint32_t* __restrict__ pi, uint32_t rows,
    float* __restrict__ tv, uint32_t* __restrict__ ti) {
  __shared__ float hv[256];
  __shared__ uint32_t hi[256];
  __shared__ int ht[256];
  const uint32_t row = blockIdx.x;
  const int t = threadIdx.x;
  if (row >= rows) return;
  const size_t base = (size_t)row * (TK_WG * TOPK);
  float v0 = pv[base + t], v1 = pv[base + 256 + t];
  uint32_t i0 = pi[base + t], i1 = pi[base + 256 + t];
  if (beats(v1, i1, v0, i0)) {
    const float tv_ = v0; v0 = v1; v1 = tv_;
    const uint32_t ti_ = i0; i0 = i1; i1 = ti_;
  }
  int ptr = 0;
  for (int pick = 0; pick < TOPK; ++pick) {
    hv[t] = (ptr == 0) ? v0 : ((ptr == 1) ? v1 : -CUDART_INF_F);
    hi[t] = (ptr == 0) ? i0 : ((ptr == 1) ? i1 : 0xffffffffu);
    ht[t] = t;
    __syncthreads();
#pragma unroll
    for (int o = 128; o > 0; o >>= 1) {
      if (t < o && beats(hv[t + o], hi[t + o], hv[t], hi[t])) {
        hv[t] = hv[t + o];
        hi[t] = hi[t + o];
        ht[t] = ht[t + o];
      }
      __syncthreads();
    }
    if (t == 0) {
      tv[(size_t)row * TOPK + pick] = hv[0];
      ti[(size_t)row * TOPK + pick] = hi[0];
    }
    const int won = ht[0];
    __syncthreads();
    if (t == won) ++ptr;
  }
}

extern "C" __global__ void __launch_bounds__(256) fn_df2_walk(
    const float* __restrict__ tv, const uint32_t* __restrict__ ti, const uint16_t* __restrict__ hid,
    const uint16_t* __restrict__ pcb, const uint16_t* __restrict__ scb,
    uint32_t anchor, uint32_t nd, uint32_t vocab,
    uint32_t* __restrict__ out_id, float* __restrict__ out_p) {
  __shared__ float part[8][TOPK];
  __shared__ uint32_t pred_s;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  if (t == 0) pred_s = anchor;
  __syncthreads();
  for (uint32_t e = 0; e < nd; ++e) {
    const uint32_t pred = pred_s;
    const float ph = (pred < vocab) ? rbf(bf(pcb[(size_t)pred * RANK + t]) * bf(hid[(size_t)e * RANK + t])) : 0.f;
    for (int c = 0; c < TOPK; ++c) {
      const uint32_t cand = ti[(size_t)e * TOPK + c];
      const float sv = (cand < vocab) ? bf(scb[(size_t)cand * RANK + t]) : 0.f;
      const float ws = warp_sum(ph * sv);
      if (lane == 0) part[warp][c] = ws;
    }
    __syncthreads();
    if (t == 0) {
      float sc[TOPK];
      float best = -CUDART_INF_F;
      int bk = -1;
      for (int c = 0; c < TOPK; ++c) {
        const uint32_t cand = ti[(size_t)e * TOPK + c];
        if (cand >= vocab) {
          sc[c] = -CUDART_INF_F;
          continue;
        }
        float dot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) dot += part[w][c];
        const float s = rbf(rbf(tv[(size_t)e * TOPK + c]) + rbf(dot));
        sc[c] = s;
        if (isfinite(s) && s > best) {
          best = s;
          bk = c;
        }
      }
      uint32_t tok = pred;
      float prob = 0.f;
      if (bk >= 0) {
        float den = 0.f;
        for (int c = 0; c < TOPK; ++c) {
          if (isfinite(sc[c])) den += expf(sc[c] - best);
        }
        tok = ti[(size_t)e * TOPK + bk];
        prob = (den > 0.f) ? (1.f / den) : 0.f;
      }
      out_id[e] = tok;
      out_p[e] = prob;
      pred_s = tok;
    }
    __syncthreads();
  }
}
