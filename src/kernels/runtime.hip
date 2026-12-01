// runtime.hip
// Project runtime facade: entry points for the DeepGEMM-on-ROCm port.
//
//   gpu_matmul_simple<in_t, out_t>  -- stage-1 reference kernel: one 16x16
//                                      wavefront tile per warp, operands
//                                      streamed straight from global memory.
//   gpu_matmul<in_t, out_t>         -- stage-2 kernel: tiled, double-buffered
//                                      through shared memory (see
//                                      gemm_wmma.hip); picks a Config for the
//                                      shape via the heuristics below.
//   gpu_matmul_fp8                  -- stage-3: E4M3 FP8 inputs with UE8M0
//                                      scales, dequantized to BF16 for the
//                                      WMMA matrix cores (gfx11/RDNA3 has no
//                                      native FP8 matrix instructions).
//
// All launchers operate on device pointers and return 0 on success.

#pragma once

#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <cstdio>
#include <type_traits>

#include "../../include/fp8.hpp"
#include "../../include/math.hpp"
#include "gemm_wmma.hip"

namespace deep_gemm {

namespace gemm {

// ---------------------------------------------------------------------------
// Stage-1 reference kernel (simple, global-memory streaming)
// ---------------------------------------------------------------------------
constexpr uint32_t kSimpleTileM = 16;
constexpr uint32_t kSimpleTileN = 16;
constexpr uint32_t kSimpleTileK = 16;
constexpr uint32_t kSimpleBlockM = 64;
constexpr uint32_t kSimpleBlockN = 64;
constexpr uint32_t kSimpleWarpsM = kSimpleBlockM / kSimpleTileM;   // 4
constexpr uint32_t kSimpleWarpsN = kSimpleBlockN / kSimpleTileN;   // 4
constexpr uint32_t kSimpleWarpsPerBlock = kSimpleWarpsM * kSimpleWarpsN;  // 16
// gfx11 compiles to wave32 by default (hipcc).
constexpr uint32_t kWarpSize = 32;
constexpr uint32_t kSimpleThreadsPerBlock = kSimpleWarpsPerBlock * kWarpSize;  // 512

template <typename in_t, typename out_t>
__global__ void gemm_wmma_simple_kernel(const in_t* __restrict__ A,
                                        const in_t* __restrict__ B,
                                        out_t* __restrict__ C,
                                        const int M,
                                        const int N,
                                        const int K,
                                        const out_t alpha,
                                        const out_t beta) {
#if defined(__HIP_DEVICE_COMPILE__)
    #pragma clang diagnostic push
    #pragma clang diagnostic ignored "-Wdeprecated-pragma"
    static_assert(__AMDGCN_WAVEFRONT_SIZE__ == kWarpSize,
                  "build with the default wave32 mode (no -mwavefrontsize64)");
    #pragma clang diagnostic pop
#endif
    const uint32_t warp = threadIdx.x / kWarpSize;
    const uint32_t wm = warp / kSimpleWarpsN;
    const uint32_t wn = warp % kSimpleWarpsN;
    const int row = blockIdx.y * static_cast<int>(kSimpleBlockM) + static_cast<int>(wm * kSimpleTileM);
    const int col = blockIdx.x * static_cast<int>(kSimpleBlockN) + static_cast<int>(wn * kSimpleTileN);
    if (row >= M || col >= N) {
        return;
    }

    using namespace rocwmma;
    fragment<matrix_a, kSimpleTileM, kSimpleTileN, kSimpleTileK, in_t, row_major> a_frag;
    fragment<matrix_b, kSimpleTileM, kSimpleTileN, kSimpleTileK, in_t, row_major> b_frag;
    fragment<accumulator, kSimpleTileM, kSimpleTileN, kSimpleTileK, out_t> acc_frag;
    fragment<accumulator, kSimpleTileM, kSimpleTileN, kSimpleTileK, out_t> c_frag;

    fill_fragment(acc_frag, static_cast<out_t>(0));
    for (int k = 0; k < K; k += static_cast<int>(kSimpleTileK)) {
        load_matrix_sync(a_frag,
                         math::advance_ptr<const in_t>(A, math::index(row, k, K) * sizeof(in_t)),
                         K, mem_row_major);
        load_matrix_sync(b_frag,
                         math::advance_ptr<const in_t>(B, math::index(k, col, N) * sizeof(in_t)),
                         N, mem_row_major);
        mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }

    load_matrix_sync(c_frag,
                     math::advance_ptr<out_t>(C, math::index(row, col, N) * sizeof(out_t)),
                     N, mem_row_major);
    #pragma unroll
    for (uint32_t i = 0; i < acc_frag.num_elements; ++i) {
        c_frag.x[i] = alpha * acc_frag.x[i] + beta * c_frag.x[i];
    }
    store_matrix_sync(math::advance_ptr<out_t>(C, math::index(row, col, N) * sizeof(out_t)),
                      c_frag, N, mem_row_major);
}

}  // namespace gemm

// ---------------------------------------------------------------------------
// Stage-1 launcher (reference)
// ---------------------------------------------------------------------------
template <typename in_t, typename out_t = float>
int gpu_matmul_simple(const in_t* d_A,
                      const in_t* d_B,
                      out_t* d_C,
                      const int M,
                      const int N,
                      const int K,
                      const out_t alpha = out_t(1),
                      const out_t beta = out_t(0),
                      hipStream_t stream = nullptr) {
    static_assert(std::is_same_v<in_t, __half> || std::is_same_v<in_t, _Float16> ||
                      std::is_same_v<in_t, hip_bfloat16>,
                  "WMMA inputs must be FP16 or BF16");
    static_assert(std::is_same_v<out_t, float>, "WMMA accumulation must be FP32");

    constexpr uint32_t kTile = gemm::kSimpleTileM;
    if (M % kTile != 0 || N % kTile != 0 || K % kTile != 0) {
        std::fprintf(stderr,
                     "gpu_matmul_simple: M (%d), N (%d) and K (%d) must all be multiples of %u\n",
                     M, N, K, kTile);
        return 1;
    }

    const dim3 grid(math::ceil_div(static_cast<std::size_t>(N), gemm::kSimpleBlockN),
                    math::ceil_div(static_cast<std::size_t>(M), gemm::kSimpleBlockM));
    const dim3 block(gemm::kSimpleThreadsPerBlock);

    gemm::gemm_wmma_simple_kernel<in_t, out_t><<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, M, N, K, alpha, beta);

    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "gpu_matmul_simple: launch failed: %s\n", hipGetErrorString(err));
        return 2;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Configuration heuristics (tuned for a 30-CU RDNA3 part; see stage2_bench)
// ---------------------------------------------------------------------------
using Cfg_64x64x32 = gemm::Config<64, 64, 32, 2, 2>;     // 128 thr, 1 frag/warp
using Cfg_64x128x32 = gemm::Config<64, 128, 32, 2, 4>;   // 256 thr, 1 frag/warp
using Cfg_128x64x32 = gemm::Config<128, 64, 32, 4, 2>;   // 256 thr, 1 frag/warp
using Cfg_128x128x32 = gemm::Config<128, 128, 32, 4, 4>; // 512 thr, 1 frag/warp
using Cfg_128x128x32_2f = gemm::Config<128, 128, 32, 4, 2>;  // 256 thr, 8 frags/warp
using Cfg_64x128x64 = gemm::Config<64, 128, 64, 2, 4>;   // 256 thr, deep K stage
using Cfg_128x64x64 = gemm::Config<128, 64, 64, 4, 2>;   // 256 thr, deep K stage

// Shape-based dispatch, tuned on stage2_bench results (30-CU RDNA3):
//   * Small shapes (operands L2-resident): the stage-1 simple kernel wins --
//     no LDS staging/sync overhead, and everything hits L2.
//   * Skinny M: 64x64x32 (more blocks per grid on a 30-CU part).
//   * Medium M / skinny N: 64x128x32 / 128x64x32.
//   * Large square: 128x128x32 with 8 fragments per wavefront (ILP).
template <typename in_t, typename out_t>
int gpu_matmul(const in_t* d_A,
               const in_t* d_B,
               out_t* d_C,
               const int M,
               const int N,
               const int K,
               const out_t alpha = out_t(1),
               const out_t beta = out_t(0),
               hipStream_t stream = nullptr) {
    // A + B + C footprint in bytes; below ~2 MB the operands stay in L2.
    const double footprint =
        (static_cast<double>(M) * K + static_cast<double>(K) * N +
         static_cast<double>(M) * N) * sizeof(in_t);
    if (footprint <= 2.0 * 1024.0 * 1024.0 &&
        M % 16 == 0 && N % 16 == 0 && K % 16 == 0) {
        return gpu_matmul_simple<in_t, out_t>(d_A, d_B, d_C, M, N, K, alpha, beta, stream);
    }
    if (M < 256) {
        return gemm::gemm_wmma<in_t, out_t, Cfg_64x64x32>(d_A, d_B, d_C, M, N, K, alpha, beta, stream);
    }
    if (M < 512) {
        return gemm::gemm_wmma<in_t, out_t, Cfg_64x128x32>(d_A, d_B, d_C, M, N, K, alpha, beta, stream);
    }
    if (N < 512) {
        return gemm::gemm_wmma<in_t, out_t, Cfg_128x64x32>(d_A, d_B, d_C, M, N, K, alpha, beta, stream);
    }
    return gemm::gemm_wmma<in_t, out_t, Cfg_128x128x32_2f>(d_A, d_B, d_C, M, N, K, alpha, beta, stream);
}

// Name of the configuration gpu_matmul would pick (for diagnostics).
inline const char* gpu_matmul_config_desc(const int M, const int N, const int K,
                                          const std::size_t in_bytes = sizeof(__half)) {
    const double footprint =
        (static_cast<double>(M) * K + static_cast<double>(K) * N +
         static_cast<double>(M) * N) * static_cast<double>(in_bytes);
    if (footprint <= 2.0 * 1024.0 * 1024.0 && M % 16 == 0 && N % 16 == 0 && K % 16 == 0) {
        return "simple (L2-resident)";
    }
    if (M < 256) return "64x64x32";
    if (M < 512) return "64x128x32";
    if (N < 512) return "128x64x32";
    return "128x128x32 (8 frags/warp)";
}

// ---------------------------------------------------------------------------
// Stage-3: FP8 GEMM entry point
// ---------------------------------------------------------------------------
inline int gpu_matmul_fp8(const math::fp8_e4m3* d_A,
                          const math::fp8_e4m3* d_B,
                          const std::uint8_t* d_a_scales,
                          const std::uint8_t* d_b_scales,
                          float* d_C,
                          const int M,
                          const int N,
                          const int K,
                          const float alpha = 1.0f,
                          const float beta = 0.0f,
                          hipStream_t stream = nullptr) {
    // Same shape heuristics as gpu_matmul (minus the L2-resident fast path,
    // which does not support FP8 inputs).
    if (M < 256) {
        return gemm::gemm_wmma_fp8<Cfg_64x64x32>(d_A, d_B, d_a_scales, d_b_scales, d_C,
                                                 M, N, K, alpha, beta, stream);
    }
    if (M < 512) {
        return gemm::gemm_wmma_fp8<Cfg_64x128x32>(d_A, d_B, d_a_scales, d_b_scales, d_C,
                                                  M, N, K, alpha, beta, stream);
    }
    if (N < 512) {
        return gemm::gemm_wmma_fp8<Cfg_128x64x32>(d_A, d_B, d_a_scales, d_b_scales, d_C,
                                                  M, N, K, alpha, beta, stream);
    }
    return gemm::gemm_wmma_fp8<Cfg_128x128x32_2f>(d_A, d_B, d_a_scales, d_b_scales, d_C,
                                                  M, N, K, alpha, beta, stream);
}

}  // namespace deep_gemm
