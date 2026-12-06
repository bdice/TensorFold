// Flash Next's BF16 read-out prompt tiles: the down at three row tiles and the up+mix (flashnext_hcn.cuh's bodies).
#include "flashnext_hcn.cuh"

#define HCN_DOWN(NAME, MT)                                                                                                 \
    extern "C" __global__ void __launch_bounds__(hcn::DN_THREADS) NAME(                                                   \
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,              \
        const uint2* __restrict__ W, float* __restrict__ PART, int M, int N, int K, int SK, int D, int NC, int SS,        \
        float eps) {                                                                                                       \
        hcn::down_body<MT, 3>(H, PSS, SCALE, W, PART, M, N, K, SK, D, NC, SS, eps);                                       \
    }

HCN_DOWN(fn_hcn_down2, 2)
HCN_DOWN(fn_hcn_down3, 3)
HCN_DOWN(fn_hcn_down4, 4)

extern "C" __global__ void __launch_bounds__(256) fn_hcn_up3(const __nv_bfloat16* __restrict__ ACT, const uint2* __restrict__ W,
                                                             const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                                             const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
                                                             float* __restrict__ XSM, int M, int D, int NC, float eps) {
#ifdef TF_FLASHNEXT_35B
    hcn::upmix_body<3, 4>(ACT, W, H, PSS, SCALE, MIXED, XSM, M, D, NC, eps);
#else
    hcn::upmix_body<3, 5>(ACT, W, H, PSS, SCALE, MIXED, XSM, M, D, NC, eps);
#endif
}

#define HCN_DOWN_FP4(NAME, MT)                                                                                             \
    extern "C" __global__ void __launch_bounds__(hcn::DN_THREADS) NAME(                                                   \
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,              \
        const uint2* __restrict__ W, const uint8_t* __restrict__ BS, float w_scale,                                       \
        float* __restrict__ PART, int M, int N, int K, int SK, int D, int NC, int SS, float eps) {                        \
        hcn::down_body_fp4<MT, 3>(H, PSS, SCALE, W, BS, w_scale, PART, M, N, K, SK, D, NC, SS, eps);                      \
    }

HCN_DOWN_FP4(fn_hcn_down2_fp4, 2)
HCN_DOWN_FP4(fn_hcn_down3_fp4, 3)
HCN_DOWN_FP4(fn_hcn_down4_fp4, 4)

extern "C" __global__ void __launch_bounds__(256) fn_hcn_up3_fp4(const __nv_bfloat16* __restrict__ ACT, const uint2* __restrict__ W,
                                                                 const uint8_t* __restrict__ BS, float w_scale,
                                                                 const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                                                 const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
                                                                 float* __restrict__ XSM, int M, int D, int NC, float eps) {
#ifdef TF_FLASHNEXT_35B
    hcn::upmix_body_fp4<3, 4>(ACT, W, BS, w_scale, H, PSS, SCALE, MIXED, XSM, M, D, NC, eps);
#else
    hcn::upmix_body_fp4<3, 5>(ACT, W, BS, w_scale, H, PSS, SCALE, MIXED, XSM, M, D, NC, eps);
#endif
}
