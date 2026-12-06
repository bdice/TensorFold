// Qwen3.5 vision tower kernels (0.6.6's --vision in bf16); epilogues add the bias to cuBLASLt's fp32, round once.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/cp_async.cuh"

__device__ __forceinline__ float bf(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float rnd(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Patch embedding plus the resampled position grid: x = bf16(acc + b) + bf16(sum_t pos[idx_t] * w_t).
extern "C" __global__ void __launch_bounds__(256) tf_qv_embed(const float* __restrict__ acc,
                                                              const __nv_bfloat16* __restrict__ bias,
                                                              const __nv_bfloat16* __restrict__ pos,
                                                              const int* __restrict__ idx,
                                                              const float* __restrict__ wts,
                                                              __nv_bfloat16* __restrict__ out, int D) {
    const long long row = blockIdx.x;
    const int* ri = idx + row * 4;
    const float* rw = wts + row * 4;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float h = rnd(acc[row * D + i] + bf(bias[i]));
        float p = 0.0f;
        for (int t = 0; t < 4; ++t) p += bf(pos[(long long)ri[t] * D + i]) * rw[t];
        out[row * D + i] = __float2bfloat16_rn(h + rnd(p));
    }
}

// LayerNorm of bf16 rows in fp32 (mean, then the biased variance about it), bf16 out; a block a row.
extern "C" __global__ void __launch_bounds__(256) tf_qv_layernorm(const __nv_bfloat16* __restrict__ x,
                                                                  const __nv_bfloat16* __restrict__ w,
                                                                  const __nv_bfloat16* __restrict__ b,
                                                                  __nv_bfloat16* __restrict__ y, int D, float eps) {
    __shared__ float part[32];
    __shared__ float stat;
    const long long row = blockIdx.x;
    const __nv_bfloat16* xr = x + row * D;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += bf(xr[i]);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) part[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < warps; ++i) t += part[i];
        stat = t / D;
    }
    __syncthreads();
    const float mean = stat;
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = bf(xr[i]) - mean;
        v += d * d;
    }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < warps; ++i) t += part[i];
        stat = rsqrtf(t / D + eps);
    }
    __syncthreads();
    const float r = stat;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        y[row * D + i] = __float2bfloat16_rn((bf(xr[i]) - mean) * r * bf(w[i]) + bf(b[i]));
}

// qkv = bf16(acc + b) split into q, k, v [heads][rows][hd]; q and k get the axial 2-D rotary in fp32 (h, then w).
extern "C" __global__ void __launch_bounds__(128) tf_qv_qkv_rope(const float* __restrict__ acc,
                                                                 const __nv_bfloat16* __restrict__ bias,
                                                                 const int* __restrict__ hw,
                                                                 const float* __restrict__ inv,
                                                                 __nv_bfloat16* __restrict__ q,
                                                                 __nv_bfloat16* __restrict__ k,
                                                                 __nv_bfloat16* __restrict__ v, int rows, int heads,
                                                                 int hd) {
    const long long row = blockIdx.x;
    const int head = blockIdx.y;
    const int D = heads * hd;
    const int half = hd / 2, quarter = hd / 4;
    const float ph = static_cast<float>(hw[row * 2]), pw = static_cast<float>(hw[row * 2 + 1]);
    const float* a = acc + row * 3 * D;
    const long long o = (static_cast<long long>(head) * rows + row) * hd;
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        const int c = head * hd + j;
        // rotate_half pairs j with j +- hd/2; angle h * inv[jj] for the first quarter's frequencies, w * inv after
        const int pj = j < half ? j + half : j - half;
        const int pc = head * hd + pj;
        const int jj = j % half;
        const float ang = jj < quarter ? ph * inv[jj] : pw * inv[jj - quarter];
        const float cs = cosf(ang), sn = sinf(ang);
        const float sign = j < half ? -1.0f : 1.0f;
        const float qx = rnd(a[c] + bf(bias[c])), qp = rnd(a[pc] + bf(bias[pc]));
        const float kx = rnd(a[D + c] + bf(bias[D + c])), kp = rnd(a[D + pc] + bf(bias[D + pc]));
        q[o + j] = __float2bfloat16_rn(qx * cs + sign * qp * sn);
        k[o + j] = __float2bfloat16_rn(kx * cs + sign * kp * sn);
        v[o + j] = __float2bfloat16_rn(a[2 * D + c] + bf(bias[2 * D + c]));
    }
}

// Attention within one image's rows [s0, s0 + n); a thread a query row, online softmax in fp32, 64-row key tiles.
template <int HD>
__device__ void qv_attention(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                             const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out, int rows,
                             int heads, int s0, int n, float scale) {
    constexpr int T = 64;
    __shared__ __nv_bfloat16 ks[T][HD];
    __shared__ __nv_bfloat16 vs[T][HD];
    const int head = blockIdx.y;
    const int qi = blockIdx.x * T + threadIdx.x;
    const bool live = qi < n;
    const long long base = static_cast<long long>(head) * rows + s0;
    float qr[HD], acc[HD];
    float m = -INFINITY, l = 0.0f;
    if (live) {
        const __nv_bfloat16* qp = q + (base + qi) * HD;
        for (int d = 0; d < HD; ++d) {
            qr[d] = bf(qp[d]) * scale;
            acc[d] = 0.0f;
        }
    }
    for (int t0 = 0; t0 < n; t0 += T) {
        const int count = min(T, n - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < count * HD; i += blockDim.x) {
            const int r = i / HD, d = i % HD;
            ks[r][d] = k[(base + t0 + r) * HD + d];
            vs[r][d] = v[(base + t0 + r) * HD + d];
        }
        __syncthreads();
        if (!live) continue;
        for (int r = 0; r < count; ++r) {
            float s = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) s += qr[d] * bf(ks[r][d]);
            const float mn = fmaxf(m, s);
            const float corr = __expf(m - mn);
            const float p = __expf(s - mn);
            l = l * corr + p;
#pragma unroll
            for (int d = 0; d < HD; ++d) acc[d] = acc[d] * corr + p * bf(vs[r][d]);
            m = mn;
        }
    }
    if (!live) return;
    const float il = 1.0f / l;
    __nv_bfloat16* op = out + static_cast<long long>(s0 + qi) * heads * HD + head * HD;
    for (int d = 0; d < HD; ++d) op[d] = __float2bfloat16_rn(acc[d] * il);
}

extern "C" __global__ void __launch_bounds__(64) tf_qv_attention72(const __nv_bfloat16* __restrict__ q,
                                                                   const __nv_bfloat16* __restrict__ k,
                                                                   const __nv_bfloat16* __restrict__ v,
                                                                   __nv_bfloat16* __restrict__ out, int rows,
                                                                   int heads, int s0, int n, float scale) {
    qv_attention<72>(q, k, v, out, rows, heads, s0, n, scale);
}

extern "C" __global__ void __launch_bounds__(64) tf_qv_attention64(const __nv_bfloat16* __restrict__ q,
                                                                   const __nv_bfloat16* __restrict__ k,
                                                                   const __nv_bfloat16* __restrict__ v,
                                                                   __nv_bfloat16* __restrict__ out, int rows,
                                                                   int heads, int s0, int n, float scale) {
    qv_attention<64>(q, k, v, out, rows, heads, s0, n, scale);
}

static __device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* addr) {
    const uint32_t p = tf_common::smem(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(p));
}

static __device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& b0, uint32_t& b1, const void* addr) {
    const uint32_t p = tf_common::smem(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(p));
}

// FlashAttention-2 BF16 Tensor Core vision attention: 4 warps (128 threads), BM=64, BN=64, 2-stage cp.async, ldmatrix.
template <int HD>
__device__ void qv_attention_tc(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out, int rows,
                                int heads, int s0, int n, float scale) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int HD_PAD = (HD + 15) & ~15;
    constexpr int STRIDE = HD_PAD + 8;  // 16B aligned + 16B pad to eliminate bank conflicts
    constexpr int HD_CHUNKS = HD / 8;   // 9 for HD=72, 8 for HD=64 (16B each)
    constexpr int K_TILES = HD_PAD / 16;
    constexpr int D_TILES = HD_PAD / 8;
    constexpr float LOG2E = 1.4426950408889634f;

    __shared__ __align__(16) __nv_bfloat16 ks[2][BN][STRIDE];
    __shared__ __align__(16) __nv_bfloat16 vs[2][BN][STRIDE];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int head = blockIdx.y;
    const int q_base = blockIdx.x * BM + warp * 16;
    const long long base = static_cast<long long>(head) * rows + s0;

    if constexpr (HD_PAD > HD) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int i = tid; i < 2 * BN; i += 128) {
            const int st = i / BN, r = i % BN;
            *reinterpret_cast<uint4*>(&ks[st][r][HD]) = z4;
            *reinterpret_cast<uint4*>(&vs[st][r][HD]) = z4;
        }
    }

    auto load_q2 = [&](int qr, int d0) -> uint32_t {
        if (qr >= n || d0 >= HD) return 0u;
        const __nv_bfloat16* p = q + (base + qr) * HD + d0;
        __nv_bfloat16 lo = p[0];
        __nv_bfloat16 hi = (d0 + 1 < HD) ? p[1] : __float2bfloat16_rn(0.0f);
        __nv_bfloat162 pair = __halves2bfloat162(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&pair);
    };

    uint32_t qa[K_TILES][4];
#pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt) {
        const int k0 = kt * 16;
        qa[kt][0] = load_q2(q_base + g, k0 + 2 * t);
        qa[kt][1] = load_q2(q_base + g + 8, k0 + 2 * t);
        qa[kt][2] = load_q2(q_base + g, k0 + 2 * t + 8);
        qa[kt][3] = load_q2(q_base + g + 8, k0 + 2 * t + 8);
    }

    float acc[D_TILES][4];
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        acc[dt][0] = 0.0f;
        acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f;
        acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    const float scale_log2 = scale * LOG2E;

    auto load_tile = [&](int stage, int t0) {
        const int count = min(BN, n - t0);
        constexpr int TOTAL = BN * HD_CHUNKS;
#pragma unroll
        for (int i = tid; i < TOTAL; i += 128) {
            const int r = i / HD_CHUNKS;
            const int ch = i % HD_CHUNKS;
            const bool ok = r < count;
            const long long off = (base + t0 + (ok ? r : 0)) * HD + ch * 8;
            tf_common::cp16z(&ks[stage][r][ch * 8], k + off, ok);
            tf_common::cp16z(&vs[stage][r][ch * 8], v + off, ok);
        }
    };

    if (n > 0) {
        load_tile(0, 0);
        tf_common::cp_commit();
    }

    for (int ti = 0, t0 = 0; t0 < n; ++ti, t0 += BN) {
        const int cur = ti & 1;
        const int count = min(BN, n - t0);
        if (t0 + BN < n) {
            load_tile(cur ^ 1, t0 + BN);
            tf_common::cp_commit();
            tf_common::cp_wait<1>();
        } else {
            tf_common::cp_wait<0>();
        }
        __syncthreads();

        float S[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = 0.0f;
            S[nt][1] = 0.0f;
            S[nt][2] = 0.0f;
            S[nt][3] = 0.0f;
            const int n0 = nt * 8;
#pragma unroll
            for (int kt = 0; kt < K_TILES; ++kt) {
                const int k0 = kt * 16;
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &ks[cur][n0 + (lane & 7)][k0 + ((lane >> 3) & 1) * 8]);
                mma_m16n8k16_bf16(S[nt], qa[kt], b0, b1);
            }
        }

        float rm0 = -INFINITY, rm1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = nt * 8 + 2 * t;
            const int c1 = c0 + 1;
            S[nt][0] = (c0 < count) ? (S[nt][0] * scale_log2) : -INFINITY;
            S[nt][1] = (c1 < count) ? (S[nt][1] * scale_log2) : -INFINITY;
            S[nt][2] = (c0 < count) ? (S[nt][2] * scale_log2) : -INFINITY;
            S[nt][3] = (c1 < count) ? (S[nt][3] * scale_log2) : -INFINITY;
            rm0 = fmaxf(rm0, fmaxf(S[nt][0], S[nt][1]));
            rm1 = fmaxf(rm1, fmaxf(S[nt][2], S[nt][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const float mn0 = fmaxf(m0, rm0);
        const float mn1 = fmaxf(m1, rm1);
        const float corr0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - mn0);
        const float corr1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - mn1);
#pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            acc[dt][0] *= corr0;
            acc[dt][1] *= corr0;
            acc[dt][2] *= corr1;
            acc[dt][3] *= corr1;
        }
        l0 *= corr0;
        l1 *= corr1;
        m0 = mn0;
        m1 = mn1;

        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = exp2f(S[nt][0] - m0);
            S[nt][1] = exp2f(S[nt][1] - m0);
            S[nt][2] = exp2f(S[nt][2] - m1);
            S[nt][3] = exp2f(S[nt][3] - m1);
            ps0 += S[nt][0] + S[nt][1];
            ps1 += S[nt][2] + S[nt][3];
        }
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
        ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
        ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
        l0 += ps0;
        l1 += ps1;

#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            uint32_t pa[4];
            pa[0] = pack_bf16x2(S[2 * kp][0], S[2 * kp][1]);
            pa[1] = pack_bf16x2(S[2 * kp][2], S[2 * kp][3]);
            pa[2] = pack_bf16x2(S[2 * kp + 1][0], S[2 * kp + 1][1]);
            pa[3] = pack_bf16x2(S[2 * kp + 1][2], S[2 * kp + 1][3]);
            const int r0 = kp * 16;
#pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                const int d0 = dt * 8;
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, &vs[cur][r0 + (lane & 15)][d0]);
                mma_m16n8k16_bf16(acc[dt], pa, b0, b1);
            }
        }
        __syncthreads();
    }

    const float il0 = 1.0f / l0;
    const float il1 = 1.0f / l1;
    const int row0 = q_base + g;
    const int row1 = q_base + g + 8;
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        const int c0 = dt * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (row0 < n) {
            __nv_bfloat16* op0 = out + static_cast<long long>(s0 + row0) * heads * HD + head * HD;
            if (c0 < HD) op0[c0] = __float2bfloat16_rn(acc[dt][0] * il0);
            if (c1 < HD) op0[c1] = __float2bfloat16_rn(acc[dt][1] * il0);
        }
        if (row1 < n) {
            __nv_bfloat16* op1 = out + static_cast<long long>(s0 + row1) * heads * HD + head * HD;
            if (c0 < HD) op1[c0] = __float2bfloat16_rn(acc[dt][2] * il1);
            if (c1 < HD) op1[c1] = __float2bfloat16_rn(acc[dt][3] * il1);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_qv_attention72_tc(const __nv_bfloat16* __restrict__ q,
                                                                       const __nv_bfloat16* __restrict__ k,
                                                                       const __nv_bfloat16* __restrict__ v,
                                                                       __nv_bfloat16* __restrict__ out, int rows,
                                                                       int heads, int s0, int n, float scale) {
    qv_attention_tc<72>(q, k, v, out, rows, heads, s0, n, scale);
}

extern "C" __global__ void __launch_bounds__(128) tf_qv_attention64_tc(const __nv_bfloat16* __restrict__ q,
                                                                       const __nv_bfloat16* __restrict__ k,
                                                                       const __nv_bfloat16* __restrict__ v,
                                                                       __nv_bfloat16* __restrict__ out, int rows,
                                                                       int heads, int s0, int n, float scale) {
    qv_attention_tc<64>(q, k, v, out, rows, heads, s0, n, scale);
}

// y = gelu(bf16(acc + b)), the tanh form (gelu_pytorch_tanh) or the erf form (nn.GELU), computed in fp32, bf16 out.
extern "C" __global__ void __launch_bounds__(256) tf_qv_bias_gelu(const float* __restrict__ acc,
                                                                  const __nv_bfloat16* __restrict__ bias,
                                                                  __nv_bfloat16* __restrict__ y, int D, int tanh_form) {
    const long long row = blockIdx.x;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float x = rnd(acc[row * D + i] + bf(bias[i]));
        float g;
        if (tanh_form) {
            const float kBeta = 0.7978845608028654f;  // sqrt(2 / pi)
            g = 0.5f * x * (1.0f + tanhf(kBeta * (x + 0.044715f * x * x * x)));
        } else {
            g = 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
        }
        y[row * D + i] = __float2bfloat16_rn(g);
    }
}

// x += bf16(acc + b), the residual add in bf16 (both operands bf16, the sum rounded).
extern "C" __global__ void __launch_bounds__(256) tf_qv_bias_residual(const float* __restrict__ acc,
                                                                      const __nv_bfloat16* __restrict__ bias,
                                                                      __nv_bfloat16* __restrict__ x, int D) {
    const long long row = blockIdx.x;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float y = rnd(acc[row * D + i] + bf(bias[i]));
        x[row * D + i] = __float2bfloat16_rn(bf(x[row * D + i]) + y);
    }
}

// y = bf16(acc + b): the merger's last Linear.
extern "C" __global__ void __launch_bounds__(256) tf_qv_bias_cast(const float* __restrict__ acc,
                                                                  const __nv_bfloat16* __restrict__ bias,
                                                                  __nv_bfloat16* __restrict__ y, int D) {
    const long long row = blockIdx.x;
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[row * D + i] = __float2bfloat16_rn(acc[row * D + i] + bf(bias[i]));
}

// A prompt chunk's image rows from the tower's features, each repeated over `copies` streams; text rows stay.
extern "C" __global__ void tf_qv_splice(const __nv_bfloat16* features, const int* src,
                                       __nv_bfloat16* out, int at, int n, int width, int copies) {
    const int row = blockIdx.x, logical = at + row, col = blockIdx.y * blockDim.x + threadIdx.x;
    if (logical >= n || col >= width * copies) return;
    const int from = src[logical];
    if (from >= 0) out[static_cast<long long>(row) * width * copies + col] =
        features[static_cast<long long>(from) * width + col % width];
}
