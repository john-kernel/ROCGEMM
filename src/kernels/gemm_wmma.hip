// gemm_wmma.hip
// Tiled, double-buffered WMMA GEMM kernel -- stage 2 of the DeepGEMM-on-ROCm
// port.
//
// C(MxN) = alpha * A(MxK) @ B(KxN) + beta * C, all row-major.
// Inputs: FP16 / BF16 (direct) or E4M3 FP8 (dequantized to BF16 on the fly,
// scales as UE8M0 bytes -- see include/fp8.hpp).
//
// Structure (per block):
//   * A/B tiles are staged into shared memory (LDS), double-buffered with
//     register prefetch: while the matrix cores chew on buffer `buf`, the
//     next tile's global loads are issued into registers; after a sync they
//     are committed to buffer `buf ^ 1`. This hides global latency behind
//     WMMA compute (RDNA3 has no cp.async, so prefetch-through-registers is
//     the standard overlap mechanism).
//   * Each wavefront computes FM x FN 16x16 WMMA accumulator fragments, so
//     the whole block covers a BM x BN tile with WM x WN wavefronts:
//         BM = WM * FM * 16,  BN = WN * FN * 16.
//   * LDS rows are padded by 8 elements (16 B) to dodge bank conflicts while
//     keeping vector-store alignment.
//
// The kernel is fully configurable via `gemm::Config<BM, BN, BK, WM, WN>`:
// the launcher picks a configuration for the shape (see pick_config in
// runtime.hip, tuned for a 30-CU RDNA3 part).
//
// Requirements:
//   direct path: M % 16 == 0, N % 16 == 0, K % 8 == 0, N % 8 == 0
//   FP8 path:    M % 16 == 0, N % 16 == 0, K % 128 == 0 (scale granularity)

#pragma once

#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <cstdio>
#include <type_traits>

#include "../../include/fp8.hpp"
#include "../../include/math.hpp"

namespace deep_gemm {
namespace gemm {

// ---------------------------------------------------------------------------
// Tile configuration
// ---------------------------------------------------------------------------
template <uint32_t BM_, uint32_t BN_, uint32_t BK_, uint32_t WM_, uint32_t WN_>
struct Config {
    static constexpr uint32_t BM = BM_;
    static constexpr uint32_t BN = BN_;
    static constexpr uint32_t BK = BK_;
    static constexpr uint32_t WM = WM_;
    static constexpr uint32_t WN = WN_;
    static constexpr uint32_t FM = BM / (WM * 16);
    static constexpr uint32_t FN = BN / (WN * 16);
    static constexpr uint32_t WARPS = WM * WN;
    static constexpr uint32_t THREADS = WARPS * 32;

    static_assert(BM % (WM * 16) == 0 && BN % (WN * 16) == 0,
                  "block tile must divide evenly into wavefront fragments");
    // Staging work must split evenly across threads (8-element vectors).
    static_assert(BM * BK % (8 * THREADS) == 0 && BK * BN % (8 * THREADS) == 0,
                  "tile staging must divide evenly across threads");
};

// LDS row padding, in elements: 8 elements = 16 B, which preserves 16-B
// alignment of padded rows for vector stores.
constexpr uint32_t kLdsPad = 8;

// ---------------------------------------------------------------------------
// Device kernel
// ---------------------------------------------------------------------------
// kFp8 selects the input path:
//   false: in_t inputs (FP16/BF16), staged as-is
//   true : fp8_e4m3 inputs + UE8M0 scales, dequantized to BF16 during staging
template <typename in_t, typename out_t, typename ConfigT, bool kFp8>
__global__ void gemm_wmma_tiled_kernel(const void* __restrict__ A,
                                       const void* __restrict__ B,
                                       const void* __restrict__ a_scales,
                                       const void* __restrict__ b_scales,
                                       out_t* __restrict__ C,
                                       const int M,
                                       const int N,
                                       const int K,
                                       const out_t alpha,
                                       const out_t beta) {
    constexpr uint32_t BM = ConfigT::BM;
    constexpr uint32_t BN = ConfigT::BN;
    constexpr uint32_t BK = ConfigT::BK;
    constexpr uint32_t WM = ConfigT::WM;
    constexpr uint32_t WN = ConfigT::WN;
    constexpr uint32_t FM = ConfigT::FM;
    constexpr uint32_t FN = ConfigT::FN;
    constexpr uint32_t THREADS = ConfigT::THREADS;
    constexpr uint32_t kLdsA = BK + kLdsPad;    // A tile row stride
    constexpr uint32_t kLdsB = BN + kLdsPad;    // B tile row stride
    constexpr uint32_t kAVecs = BM * BK / (8 * THREADS);  // staging vectors/thread
    constexpr uint32_t kBVecs = BK * BN / (8 * THREADS);

    // MMA operates on comp_t: the native input type, or BF16 for the FP8 path.
    using comp_t = std::conditional_t<kFp8, hip_bfloat16, in_t>;
    using src_t = std::conditional_t<kFp8, math::fp8_e4m3, in_t>;

    alignas(16) __shared__ comp_t sA[2][BM * kLdsA];
    alignas(16) __shared__ comp_t sB[2][BK * kLdsB];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t wm = warp / WN;
    const uint32_t wn = warp % WN;
    const int block_row = blockIdx.y * static_cast<int>(BM);
    const int block_col = blockIdx.x * static_cast<int>(BN);

    const src_t* A_src = static_cast<const src_t*>(A);
    const src_t* B_src = static_cast<const src_t*>(B);
    const uint8_t* a_scale_u8 = static_cast<const uint8_t*>(a_scales);
    const uint8_t* b_scale_u8 = static_cast<const uint8_t*>(b_scales);
    const int k_scale_blocks = K / 128;

    // ---- staging: load 8 elements into `dst`, with bounds checks ----------
    // vector `i` of this thread covers tile offset (tid + i * THREADS) * 8.
    const auto ldg_a = [&](const int k, const uint32_t i, comp_t* dst) {
        const uint32_t off = (tid + i * THREADS) * 8;
        const uint32_t r = off / BK;
        const uint32_t c = off % BK;
        const int g_row = block_row + static_cast<int>(r);
        const int g_col = k + static_cast<int>(c);
        if (g_row < M && g_col < K) {
            if constexpr (kFp8) {
                const float sf = math::get_ue8m0_sf<float>(
                    a_scale_u8[g_row * k_scale_blocks + g_col / 128]);
                const uint64_t raw =
                    *reinterpret_cast<const uint64_t*>(&A_src[math::index(g_row, g_col, K)]);
                #pragma unroll
                for (uint32_t j = 0; j < 8; ++j) {
                    dst[j] = static_cast<comp_t>(
                        math::fp8_to_float(math::fp8_e4m3{static_cast<uint8_t>(raw >> (8 * j))}) * sf);
                }
            } else {
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(&A_src[math::index(g_row, g_col, K)]);
                const comp_t* h = reinterpret_cast<const comp_t*>(&raw);
                #pragma unroll
                for (uint32_t j = 0; j < 8; ++j) {
                    dst[j] = h[j];
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                dst[j] = comp_t(0);
            }
        }
    };

    const auto ldg_b = [&](const int k, const uint32_t i, comp_t* dst) {
        const uint32_t off = (tid + i * THREADS) * 8;
        const uint32_t r = off / BN;
        const uint32_t c = off % BN;
        const int g_row = k + static_cast<int>(r);
        const int g_col = block_col + static_cast<int>(c);
        if (g_row < K && g_col < N) {
            if constexpr (kFp8) {
                // Per-channel scales: 8 consecutive UE8M0 bytes.
                const uint64_t sraw = *reinterpret_cast<const uint64_t*>(&b_scale_u8[g_col]);
                const uint64_t raw =
                    *reinterpret_cast<const uint64_t*>(&B_src[math::index(g_row, g_col, N)]);
                #pragma unroll
                for (uint32_t j = 0; j < 8; ++j) {
                    const float sf = math::get_ue8m0_sf<float>(
                        static_cast<uint8_t>(sraw >> (8 * j)));
                    dst[j] = static_cast<comp_t>(
                        math::fp8_to_float(math::fp8_e4m3{static_cast<uint8_t>(raw >> (8 * j))}) * sf);
                }
            } else {
                const uint4 raw =
                    *reinterpret_cast<const uint4*>(&B_src[math::index(g_row, g_col, N)]);
                const comp_t* h = reinterpret_cast<const comp_t*>(&raw);
                #pragma unroll
                for (uint32_t j = 0; j < 8; ++j) {
                    dst[j] = h[j];
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                dst[j] = comp_t(0);
            }
        }
    };

    // ---- main loop --------------------------------------------------------
    const int num_steps = static_cast<int>(math::ceil_div(K, BK));

    // Prologue: stage tile k = 0 into buffer 0.
    {
        comp_t pre[8];
        #pragma unroll
        for (uint32_t i = 0; i < kAVecs; ++i) {
            ldg_a(0, i, pre);
            const uint32_t off = (tid + i * THREADS) * 8;
            const uint32_t r = off / BK;
            const uint32_t c = off % BK;
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                sA[0][r * kLdsA + c + j] = pre[j];
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < kBVecs; ++i) {
            ldg_b(0, i, pre);
            const uint32_t off = (tid + i * THREADS) * 8;
            const uint32_t r = off / BN;
            const uint32_t c = off % BN;
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                sB[0][r * kLdsB + c + j] = pre[j];
            }
        }
    }
    __syncthreads();

    // Accumulators: one 16x16 fragment per (fm, fn).
    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, out_t> acc[FM][FN];
    #pragma unroll
    for (uint32_t fm = 0; fm < FM; ++fm) {
        #pragma unroll
        for (uint32_t fn = 0; fn < FN; ++fn) {
            rocwmma::fill_fragment(acc[fm][fn], static_cast<out_t>(0));
        }
    }

    for (int step = 0; step < num_steps; ++step) {
        const int k = step * static_cast<int>(BK);
        const int buf = step & 1;
        const bool has_next = (step + 1 < num_steps);

        // Prefetch the next tile into registers (global loads issue before
        // the MMAs below, overlapping with compute).
        comp_t a_pre[kAVecs][8];
        comp_t b_pre[kBVecs][8];
        if (has_next) {
            const int nk = k + static_cast<int>(BK);
            #pragma unroll
            for (uint32_t i = 0; i < kAVecs; ++i) {
                ldg_a(nk, i, a_pre[i]);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kBVecs; ++i) {
                ldg_b(nk, i, b_pre[i]);
            }
        }

        // Compute: FM x FN WMMA accumulates from buffer `buf`. Each staged
        // tile is BK deep, so it is consumed in BK/16 k-slices of 16x16x16.
        #pragma unroll
        for (uint32_t fm = 0; fm < FM; ++fm) {
            #pragma unroll
            for (uint32_t fn = 0; fn < FN; ++fn) {
                const int frow = block_row + static_cast<int>((wm * FM + fm) * 16);
                const int fcol = block_col + static_cast<int>((wn * FN + fn) * 16);
                if (frow < M && fcol < N) {
                    #pragma unroll
                    for (uint32_t kk = 0; kk < BK; kk += 16) {
                        rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, comp_t, rocwmma::row_major> a_frag;
                        rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, comp_t, rocwmma::row_major> b_frag;
                        rocwmma::load_matrix_sync(a_frag,
                                                  &sA[buf][(wm * FM + fm) * 16 * kLdsA + kk],
                                                  kLdsA, rocwmma::mem_row_major);
                        rocwmma::load_matrix_sync(b_frag,
                                                  &sB[buf][kk * kLdsB + (wn * FN + fn) * 16],
                                                  kLdsB, rocwmma::mem_row_major);
                        rocwmma::mma_sync(acc[fm][fn], a_frag, b_frag, acc[fm][fn]);
                    }
                }
            }
        }

        if (!has_next) {
            break;
        }

        // Everyone is done reading `buf`: commit the prefetched tile.
        __syncthreads();
        #pragma unroll
        for (uint32_t i = 0; i < kAVecs; ++i) {
            const uint32_t off = (tid + i * THREADS) * 8;
            const uint32_t r = off / BK;
            const uint32_t c = off % BK;
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                sA[buf ^ 1][r * kLdsA + c + j] = a_pre[i][j];
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < kBVecs; ++i) {
            const uint32_t off = (tid + i * THREADS) * 8;
            const uint32_t r = off / BN;
            const uint32_t c = off % BN;
            #pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                sB[buf ^ 1][r * kLdsB + c + j] = b_pre[i][j];
            }
        }
        __syncthreads();
    }

    // ---- epilogue: D = alpha * acc + beta * C ------------------------------
    #pragma unroll
    for (uint32_t fm = 0; fm < FM; ++fm) {
        #pragma unroll
        for (uint32_t fn = 0; fn < FN; ++fn) {
            const int frow = block_row + static_cast<int>((wm * FM + fm) * 16);
            const int fcol = block_col + static_cast<int>((wn * FN + fn) * 16);
            if (frow >= M || fcol >= N) {
                continue;
            }
            rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, out_t> c_frag;
            rocwmma::load_matrix_sync(c_frag, &C[frow * N + fcol], N, rocwmma::mem_row_major);
            #pragma unroll
            for (uint32_t i = 0; i < c_frag.num_elements; ++i) {
                c_frag.x[i] = alpha * acc[fm][fn].x[i] + beta * c_frag.x[i];
            }
            rocwmma::store_matrix_sync(&C[frow * N + fcol], c_frag, N, rocwmma::mem_row_major);
        }
    }
}

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------

// Tiled WMMA GEMM on device pointers (FP16/BF16). Returns 0 on success.
template <typename in_t, typename out_t, typename ConfigT>
int gemm_wmma(const in_t* d_A,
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

    if (M % 16 != 0 || N % 16 != 0 || K % 8 != 0 || N % 8 != 0) {
        std::fprintf(stderr,
                     "gemm_wmma: M (%d), N (%d) must be multiples of 16, K (%d) and N multiples of 8\n",
                     M, N, K);
        return 1;
    }

    const dim3 grid(math::ceil_div(static_cast<std::size_t>(N), ConfigT::BN),
                    math::ceil_div(static_cast<std::size_t>(M), ConfigT::BM));
    const dim3 block(ConfigT::THREADS);

    gemm_wmma_tiled_kernel<in_t, out_t, ConfigT, false><<<grid, block, 0, stream>>>(
        d_A, d_B, nullptr, nullptr, d_C, M, N, K, alpha, beta);

    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "gemm_wmma: launch failed: %s\n", hipGetErrorString(err));
        return 2;
    }
    return 0;
}

// FP8 GEMM: E4M3 inputs with UE8M0 scales (DeepGEMM simple layout):
//   d_a_scales: (M, K/128) bytes, block-wise along K
//   d_b_scales: (N,) bytes, per channel
// Accumulation/output FP32.
template <typename ConfigT>
int gemm_wmma_fp8(const math::fp8_e4m3* d_A,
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
    if (M % 16 != 0 || N % 16 != 0 || K % 128 != 0) {
        std::fprintf(stderr,
                     "gemm_wmma_fp8: M (%d), N (%d) must be multiples of 16, K (%d) a multiple of 128\n",
                     M, N, K);
        return 1;
    }

    const dim3 grid(math::ceil_div(static_cast<std::size_t>(N), ConfigT::BN),
                    math::ceil_div(static_cast<std::size_t>(M), ConfigT::BM));
    const dim3 block(ConfigT::THREADS);

    gemm_wmma_tiled_kernel<hip_bfloat16, float, ConfigT, true><<<grid, block, 0, stream>>>(
        d_A, d_B, d_a_scales, d_b_scales, d_C, M, N, K, alpha, beta);

    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        std::fprintf(stderr, "gemm_wmma_fp8: launch failed: %s\n", hipGetErrorString(err));
        return 2;
    }
    return 0;
}

}  // namespace gemm
}  // namespace deep_gemm
