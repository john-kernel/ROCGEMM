// math.hpp
// Reusable, header-only linear-algebra / math helpers for HIP GEMM work.
//
// Part 1 -- host helpers (gemm_ref, fill_*, error metrics): deliberately kept
//           free of any HIP dependency so they can also be used from plain
//           C++ test code.
// Part 2 -- device-side math ops ported from DeepGEMM
//           (deep_gemm/include/deep_gemm/common/math.cuh and
//           csrc/utils/math.hpp) and retargeted to HIP:
//             * CUDA's 32-lane warp semantics are preserved on wave32/wave64
//               hardware by passing an explicit shuffle width of 32. HIP
//               wavefronts may be 32 or 64 lanes (gfx11 defaults to wave32;
//               wave64 builds contain two 32-lane groups per wavefront).
//             * HIP's __shfl_*_sync intrinsics require 64-bit masks (CUDA
//               uses 32-bit masks).
//             * ptx::get_lane_idx / cutlass::canonical_warp_idx_sync are
//               replaced by threadIdx-based helpers (1-D thread blocks,
//               matching DeepGEMM's canonical layout assumption).
//           Not ported yet: the NVIDIA SM100 packed-BF16x2/FP8x2 helpers
//           (cast_into_bf16x2, get_packed_bf16_amax, scale_bf16x2_into_fp8x4)
//           -- HIP has no bf16x2/fp8x2 intrinsics. The UE8M0 scale-factor
//           helpers were ported in a CUTLASS-free form (see below).

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(__HIPCC__)
  #include <hip/hip_runtime.h>
  #include <hip/hip_fp16.h>
  #include <hip/hip_bfloat16.h>
  #define MATH_HOST_DEVICE __host__ __device__
  #define MATH_DEVICE __device__
#elif defined(__CUDACC__)
  #include <cuda_runtime.h>
  #define MATH_HOST_DEVICE __host__ __device__
  #define MATH_DEVICE __device__
#else
  #define MATH_HOST_DEVICE
  #define MATH_DEVICE
#endif

namespace math {

// ---------------------------------------------------------------------------
// Part 1: host helpers
// ---------------------------------------------------------------------------

// Ceiling integer division, useful for grid dimensions.
MATH_HOST_DEVICE inline std::size_t ceil_div(std::size_t n, std::size_t d) {
    return (n + d - 1) / d;
}

// Row-major linear index for a matrix element with leading dimension ld.
MATH_HOST_DEVICE inline std::size_t index(std::size_t row,
                                          std::size_t col,
                                          std::size_t ld) {
    return row * ld + col;
}

// Type used for error metrics of a given storage type (half -> float, so the
// metrics are computed in real precision instead of quantized precision).
namespace detail {
template <typename T>
struct metric_traits {
    using type = T;
};
#if defined(__HIPCC__)
template <>
struct metric_traits<__half> {
    using type = float;
};
template <>
struct metric_traits<hip_bfloat16> {
    using type = float;
};
#endif
}  // namespace detail

template <typename T>
using metric_t = typename detail::metric_traits<T>::type;

// Fill [data, data + n) with uniform values in [-1, 1) from a 32-bit LCG.
// Computed in float so it also works for quantized types (half, bf16, ...).
template <typename T>
inline void fill_uniform(T* data, std::size_t n, std::uint32_t seed = 0xC0FFEEu) {
    std::uint32_t s = seed;
    const float scale = 1.0f / static_cast<float>(std::numeric_limits<std::uint32_t>::max());
    for (std::size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        data[i] = static_cast<T>((2.0f * static_cast<float>(s) * scale) - 1.0f);
    }
}

// Fill [data, data + n) with a constant value.
template <typename T>
inline void fill_constant(T* data, std::size_t n, T value = T(0)) {
    for (std::size_t i = 0; i < n; ++i) {
        data[i] = value;
    }
}

// CPU reference GEMM: C = alpha * (A @ B) + beta * C, row-major.
template <typename T>
inline void gemm_ref(std::size_t M,
                     std::size_t N,
                     std::size_t K,
                     T alpha,
                     const T* A, std::size_t lda,
                     const T* B, std::size_t ldb,
                     T beta,
                     T* C, std::size_t ldc) {
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            T acc = T(0);
            for (std::size_t k = 0; k < K; ++k) {
                acc += A[index(i, k, lda)] * B[index(k, j, ldb)];
            }
            C[index(i, j, ldc)] = alpha * acc + beta * C[index(i, j, ldc)];
        }
    }
}

// Convenience overload for tightly packed row-major matrices
// (A is MxK, B is KxN, C is MxN).
template <typename T>
inline void gemm_ref(std::size_t M,
                     std::size_t N,
                     std::size_t K,
                     const T* A,
                     const T* B,
                     T* C,
                     T alpha = T(1),
                     T beta = T(0)) {
    gemm_ref<T>(M, N, K, alpha, A, K, B, N, beta, C, N);
}

// Mixed-precision reference GEMM: quantized inputs (half/bf16/...), higher
// precision accumulator (float). Matches the WMMA kernel's FP32 accumulate.
template <typename in_t, typename acc_t>
inline void gemm_ref(std::size_t M,
                     std::size_t N,
                     std::size_t K,
                     acc_t alpha,
                     const in_t* A, std::size_t lda,
                     const in_t* B, std::size_t ldb,
                     acc_t beta,
                     acc_t* C, std::size_t ldc) {
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            acc_t acc = acc_t(0);
            for (std::size_t k = 0; k < K; ++k) {
                acc += static_cast<acc_t>(A[index(i, k, lda)]) *
                       static_cast<acc_t>(B[index(k, j, ldb)]);
            }
            C[index(i, j, ldc)] = alpha * acc + beta * C[index(i, j, ldc)];
        }
    }
}

// Maximum absolute difference between two arrays.
template <typename T>
inline metric_t<T> max_abs_error(const T* a, const T* b, std::size_t n) {
    using M = metric_t<T>;
    M max_err = M(0);
    for (std::size_t i = 0; i < n; ++i) {
        const M err = std::fabs(static_cast<M>(a[i]) - static_cast<M>(b[i]));
        if (err > max_err) {
            max_err = err;
        }
    }
    return max_err;
}

// Relative L2 error: ||a - b||_2 / (||b||_2 + tiny).
template <typename T>
inline metric_t<T> rel_l2_error(const T* a, const T* b, std::size_t n) {
    using M = metric_t<T>;
    M num = M(0);
    M den = M(0);
    for (std::size_t i = 0; i < n; ++i) {
        const M d = static_cast<M>(a[i]) - static_cast<M>(b[i]);
        num += d * d;
        den += static_cast<M>(b[i]) * static_cast<M>(b[i]);
    }
    return std::sqrt(num) / (std::sqrt(den) + M(1e-30));
}

// ---------------------------------------------------------------------------
// FP8 scale-factor helpers (UE8M0)
// Ported from DeepGEMM without CUTLASS: `fp8_kind` replaces
// cutlass::float_e4m3_t / cutlass::float_e2m1_t as the quantization tag.
// Kept outside the HIP-only section so they also work from plain C++ (the
// BF16 instantiations require a HIP/bf16-providing context).
// ---------------------------------------------------------------------------
enum class fp8_kind : uint32_t {
    e4m3 = 0,
    e2m1 = 1,
};

// Bit-level type cast (host + device; HIP has no constexpr bit_cast in C++17).
template <typename To, typename From>
MATH_HOST_DEVICE inline To bit_cast(const From& from) {
    static_assert(sizeof(To) == sizeof(From), "bit_cast: size mismatch");
    To to;
    memcpy(&to, &from, sizeof(To));
    return to;
}

// Select a power-of-two UE8M0 SF mapping `amax` into the finite range of the
// quantized type: the carry of the integer addition performs the exponent
// ceiling (carry iff the amax mantissa exceeds the max finite value's
// mantissa). Equivalent to DeepGEMM's get_ue8m0_sf_exp.
template <fp8_kind kQuant, typename dtype_t>
MATH_HOST_DEVICE uint32_t get_ue8m0_sf_exp(const dtype_t& amax) {
    static_assert(std::is_same_v<dtype_t, float>
#if defined(__HIPCC__)
                      || std::is_same_v<dtype_t, hip_bfloat16>
#endif
                  ,
                  "The input type must be FP32 or BF16");
    constexpr bool kIsFP32 = std::is_same_v<dtype_t, float>;
    constexpr bool kIsFP8 = (kQuant == fp8_kind::e4m3);
    constexpr uint32_t kMantissaBits = kIsFP32 ? 23 : 7;
    constexpr uint32_t kMantissaMask = (1u << kMantissaBits) - 1;
    // mantissa(1.75) or mantissa(1.5), scaled to the input format's mantissa width
    constexpr uint32_t kQuantMaxMantissa = (kIsFP8 ? 0x60u : 0x40u) << (kMantissaBits - 7);
    // 448 = 1.75 * 2 ^ 8, 6 = 1.5 * 2 ^ 2
    constexpr uint32_t kQuantMaxExponent = kIsFP8 ? 8 : 2;
    // Exponent floors match the per-token cast kernel's amax clamps:
    // `max(amax, 1e-4)` for E4M3 (2 ^ -22), `max(amax, 6 * 2 ^ -126)` for E2M1 (2 ^ -126)
    constexpr uint32_t kMinSFExponent = kIsFP8 ? 105 : 1;

    uint32_t amax_bits;
    if constexpr (kIsFP32) {
        amax_bits = bit_cast<uint32_t>(amax);
    } else {
        amax_bits = bit_cast<uint16_t>(amax);
    }
    const uint32_t rounded_exp = (amax_bits + kMantissaMask - kQuantMaxMantissa) >> kMantissaBits;
    const uint32_t clamped = rounded_exp > (kMinSFExponent + kQuantMaxExponent)
                                 ? rounded_exp
                                 : (kMinSFExponent + kQuantMaxExponent);
    return clamped - kQuantMaxExponent;
}

// The `dtype_t` sf_inv of a UE8M0 SF exponent (reciprocal biased exponents sum
// to 254): a power of two, exact in both output formats. This is what the
// per-token cast multiplies by: x_fp8 = x * sf_inv.
// Equivalent to DeepGEMM's get_ue8m0_sf_inv.
template <typename dtype_t>
MATH_HOST_DEVICE auto get_ue8m0_sf_inv(const uint32_t& sf_exp) {
    if constexpr (std::is_same_v<dtype_t, float>) {
        return bit_cast<float>((254u - sf_exp) << 23);
    } else {
#if defined(__HIPCC__)
        static_assert(std::is_same_v<dtype_t, hip_bfloat16>, "The output type must be FP32 or BF16");
        return bit_cast<hip_bfloat16>(static_cast<uint16_t>((254u - sf_exp) << 7));
#else
        static_assert(std::is_same_v<dtype_t, float>, "The output type must be FP32 or BF16");
        return bit_cast<float>((254u - sf_exp) << 23);
#endif
    }
}

// The `dtype_t` sf (scale) of a UE8M0 SF exponent: sf = 2^(sf_exp - 127) =
// 1 / sf_inv. This is what dequantization multiplies by: x = x_fp8 * sf.
template <typename dtype_t>
MATH_HOST_DEVICE auto get_ue8m0_sf(const uint32_t& sf_exp) {
    if constexpr (std::is_same_v<dtype_t, float>) {
        return bit_cast<float>(sf_exp << 23);
    } else {
#if defined(__HIPCC__)
        static_assert(std::is_same_v<dtype_t, hip_bfloat16>, "The output type must be FP32 or BF16");
        return bit_cast<hip_bfloat16>(static_cast<uint16_t>(sf_exp << 7));
#else
        static_assert(std::is_same_v<dtype_t, float>, "The output type must be FP32 or BF16");
        return bit_cast<float>(sf_exp << 23);
#endif
    }
}

// ---------------------------------------------------------------------------
// Part 2: DeepGEMM `common/math.cuh` port (device-side)
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)

/// Pointer operations
/// (deep_gemm::math::advance_ptr)
template <typename dtype_t = void>
MATH_HOST_DEVICE dtype_t* advance_ptr(const void* ptr, const uint64_t num_bytes) {
    return reinterpret_cast<dtype_t*>(const_cast<uint8_t*>(static_cast<const uint8_t*>(ptr)) + num_bytes);
}

/// Math functions
/// (deep_gemm::math::constexpr_ceil_div / align / constexpr_align /
///  constexpr_gcd / constexpr_min / swap)
template <typename T>
MATH_HOST_DEVICE constexpr T constexpr_ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

template <typename T, bool kDoCeilAlignment = true>
MATH_HOST_DEVICE T align(T a, T b) {
    return (kDoCeilAlignment ? ceil_div(a, b) : (a / b)) * b;
}

template <typename T>
MATH_HOST_DEVICE constexpr T constexpr_align(T a, T b) {
    return constexpr_ceil_div(a, b) * b;
}

template <typename T>
MATH_HOST_DEVICE constexpr T constexpr_gcd(T a, T b) {
    return b == 0 ? a : constexpr_gcd(b, a % b);
}

template <typename T>
MATH_HOST_DEVICE constexpr T constexpr_min(T a, T b) {
    return a < b ? a : b;
}

template <typename T>
MATH_DEVICE void swap(T& a, T& b) {
    T temp = a;
    a = b;
    b = temp;
}

/// Fast reciprocal
/// (deep_gemm::math::fast_rcp; CUDA's `rcp.approx.ftz.f32` is AMDGCN's
/// `v_rcp_f32`)
MATH_HOST_DEVICE inline float fast_rcp(const float& x) {
#if defined(__AMDGCN__)
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0f / x;
#endif
}

/// Packed float FMA
/// (deep_gemm::math::fma2; no FFMA2 on RDNA, so two scalar FMAs)
MATH_DEVICE inline float2 fma2(const float2& a, const float2& b, const float2& c) {
    return make_float2(__fmaf_rn(a.x, b.x, c.x),
                       __fmaf_rn(a.y, b.y, c.y));
}

/// Reduction
/// (deep_gemm::math::warp_inclusive_sum / cta_exclusive_sum / warp_reduce)
///
/// DeepGEMM assumes CUDA's 32-lane warps. HIP wavefronts may be wave32 or
/// wave64 (gfx11 defaults to wave32), so every shuffle below pins width = 32:
/// each 32-lane group inside a wavefront behaves exactly like a CUDA warp.
/// HIP also requires 64-bit masks for __shfl_*_sync.
constexpr uint64_t kFullWarpMask = 0xffffffffffffffffull;

// Lane index / warp index inside a 1-D thread block (canonical layout).
MATH_DEVICE inline uint32_t lane_idx() {
    return threadIdx.x & 31u;
}
MATH_DEVICE inline uint32_t warp_idx() {
    return threadIdx.x >> 5u;
}

template <typename T>
MATH_DEVICE T warp_inclusive_sum(T value, const uint32_t lane) {
    #pragma unroll
    for (uint32_t offset = 1; offset < 32; offset <<= 1) {
        const T synced = __shfl_up_sync(kFullWarpMask, value, offset, 32u);
        if (lane >= offset) {
            value += synced;
        }
    }
    return value;
}

// Block-wide exclusive prefix sum. Synchronizes the block before reusing
// `warp_sums`. `total` receives the full CTA sum (all warps).
template <uint32_t kNumThreads, typename T>
MATH_DEVICE T cta_exclusive_sum(const T value, T* warp_sums, T& total) {
    constexpr uint32_t kNumWarps = kNumThreads / 32;
    static_assert(kNumThreads >= 32 && kNumThreads % 32 == 0 && kNumWarps <= 32,
                  "Invalid CTA scan shape");

    const uint32_t lane = lane_idx();
    const uint32_t widx = warp_idx();
    const T lane_sum = warp_inclusive_sum(value, lane);
    if (lane == 31) {
        warp_sums[widx] = lane_sum;
    }
    __syncthreads();

    const T warp_total = lane < kNumWarps ? warp_sums[lane] : T(0);
    const T warp_sum = warp_inclusive_sum(warp_total, lane);
    total = __shfl_sync(kFullWarpMask, warp_sum, static_cast<int>(kNumWarps - 1), 32u);
    return lane_sum - value +
           __shfl_sync(kFullWarpMask, warp_sum - warp_total, static_cast<int>(widx), 32u);
}

template <uint32_t kNumThreads, typename T>
MATH_DEVICE T cta_exclusive_sum(const T value, T* warp_sums) {
    T total;
    return cta_exclusive_sum<kNumThreads>(value, warp_sums, total);
}

// Operation functors
// (deep_gemm::math::Reduce*; `fmaxf`/`fminf` lower to single FMNMX
// instructions, generic float ternaries cannot)
template <typename T>
struct ReduceSum { MATH_DEVICE T operator()(T a, T b) const { return a + b; } };
template <typename T>
struct ReduceMax { MATH_DEVICE T operator()(T a, T b) const { return a > b ? a : b; } };
template <typename T>
struct ReduceMin { MATH_DEVICE T operator()(T a, T b) const { return a < b ? a : b; } };
template <>
struct ReduceMax<float> { MATH_DEVICE float operator()(float a, float b) const { return fmaxf(a, b); } };
template <>
struct ReduceMin<float> { MATH_DEVICE float operator()(float a, float b) const { return fminf(a, b); } };
template <>
struct ReduceMax<__half> { MATH_DEVICE __half operator()(__half a, __half b) const { return __hmax(a, b); } };
template <typename T>
struct ReduceAnd { MATH_DEVICE T operator()(T a, T b) const { return a & b; } };
template <typename T>
struct ReduceOr  { MATH_DEVICE T operator()(T a, T b) const { return a | b; } };

// Unified reduction function
template <uint32_t kNumLanesPerGroup, bool kIntergroupReduce, typename T, typename Op>
MATH_DEVICE T warp_reduce(T value, Op op) {
    static_assert(kNumLanesPerGroup == 32 || kNumLanesPerGroup == 16 || kNumLanesPerGroup == 8 ||
                      kNumLanesPerGroup == 4 || kNumLanesPerGroup == 2 || kNumLanesPerGroup == 1,
                  "Invalid number of lanes");
    if constexpr (kIntergroupReduce) {
        if constexpr (kNumLanesPerGroup <= 1) value = op(value, __shfl_xor_sync(kFullWarpMask, value, 1, 32u));
        if constexpr (kNumLanesPerGroup <= 2) value = op(value, __shfl_xor_sync(kFullWarpMask, value, 2, 32u));
        if constexpr (kNumLanesPerGroup <= 4) value = op(value, __shfl_xor_sync(kFullWarpMask, value, 4, 32u));
        if constexpr (kNumLanesPerGroup <= 8) value = op(value, __shfl_xor_sync(kFullWarpMask, value, 8, 32u));
        if constexpr (kNumLanesPerGroup <= 16) value = op(value, __shfl_xor_sync(kFullWarpMask, value, 16, 32u));
    } else {
        if constexpr (kNumLanesPerGroup >= 32) value = op(value, __shfl_xor_sync(kFullWarpMask, value, 16, 32u));
        if constexpr (kNumLanesPerGroup >= 16) value = op(value, __shfl_xor_sync(kFullWarpMask, value, 8, 32u));
        if constexpr (kNumLanesPerGroup >= 8) value = op(value, __shfl_xor_sync(kFullWarpMask, value, 4, 32u));
        if constexpr (kNumLanesPerGroup >= 4) value = op(value, __shfl_xor_sync(kFullWarpMask, value, 2, 32u));
        if constexpr (kNumLanesPerGroup >= 2) value = op(value, __shfl_xor_sync(kFullWarpMask, value, 1, 32u));
    }
    return value;
}

// Convenience aliases
template <uint32_t kNumLanesPerGroup = 32, bool kIntergroupReduce = false, typename T>
MATH_DEVICE T warp_reduce_sum(T value) {
    return warp_reduce<kNumLanesPerGroup, kIntergroupReduce, T>(value, ReduceSum<T>{});
}

template <uint32_t kNumLanesPerGroup = 32, bool kIntergroupReduce = false, typename T>
MATH_DEVICE T warp_reduce_max(T value) {
    return warp_reduce<kNumLanesPerGroup, kIntergroupReduce, T>(value, ReduceMax<T>{});
}

#endif  // defined(__HIPCC__)

}  // namespace math

#undef MATH_HOST_DEVICE
#undef MATH_DEVICE
