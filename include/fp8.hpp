// fp8.hpp
// E4M3 FP8 type and block-wise quantization helpers for the FP8 GEMM path.
//
// DeepGEMM uses CUTLASS's float_e4m3_t (and CUDA's __nv_cvt_float_to_fp8).
// HIP has no native FP8 types on gfx11, so this header provides:
//   * fp8_e4m3       -- a one-byte E4M3 storage type
//   * fp8_from_float -- round-to-nearest-even conversion with saturation to
//                       the max finite value (448); subnormal results are
//                       flushed to zero (documented deviation from CUTLASS,
//                       which supports E4M3 subnormals)
//   * fp8_to_float   -- exact decode (including subnormals, for reference)
//   * cast_to_fp8_blockwise_a / cast_to_fp8_per_channel_b
//                       -- DeepGEMM's simple FP8 GEMM layout: A is scaled per
//                       128-wide K block, B per N channel. Scales are stored
//                       as UE8M0 bytes (one byte exponent, bias 127), exactly
//                       like DeepGEMM's 1d1d kernels: the cast multiplies by
//                       sf_inv = 2^(127 - ue) (math::get_ue8m0_sf_inv) and
//                       dequantization multiplies by sf = 2^(ue - 127)
//                       (math::get_ue8m0_sf), which the device kernel does
//                       during LDS staging.
//
// All functions are usable from plain C++ (host) and from HIP device code.

#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__HIPCC__)
  #include <hip/hip_runtime.h>
  #define FP8_HOST_DEVICE __host__ __device__
#elif defined(__CUDACC__)
  #define FP8_HOST_DEVICE __host__ __device__
#else
  #define FP8_HOST_DEVICE
#endif

#include "math.hpp"

namespace math {

struct fp8_e4m3;
FP8_HOST_DEVICE inline fp8_e4m3 fp8_from_float(const float x);
FP8_HOST_DEVICE inline float fp8_to_float(const fp8_e4m3 v);

/// E4M3 FP8 storage type (matches cutlass::float_e4m3_t bit layout)
struct fp8_e4m3 {
    std::uint8_t data;

    FP8_HOST_DEVICE fp8_e4m3() : data(0) {}
    FP8_HOST_DEVICE explicit fp8_e4m3(const std::uint8_t bits) : data(bits) {}
    FP8_HOST_DEVICE fp8_e4m3(const fp8_e4m3&) = default;
    FP8_HOST_DEVICE fp8_e4m3& operator=(const fp8_e4m3&) = default;
    FP8_HOST_DEVICE explicit fp8_e4m3(const float x) : data(fp8_from_float(x).data) {}
    FP8_HOST_DEVICE explicit operator float() const { return fp8_to_float(*this); }
};

// float -> E4M3, round-to-nearest-even, saturating.
//   |x| >= 448  -> +/- max finite (448)
//   NaN / Inf   -> NaN (0x7F / 0xFF)
//   subnormal results -> flushed to +/-0
FP8_HOST_DEVICE inline fp8_e4m3 fp8_from_float(const float x) {
    const uint32_t bits = bit_cast<uint32_t>(x);
    const uint32_t sign = (bits >> 31) & 1u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {  // inf/nan -> NaN with sign
        return fp8_e4m3{static_cast<uint8_t>(0x7Fu | (sign << 7))};
    }

    // Round the 23-bit mantissa to 3 bits (RNE): add half-ulp (2^19) plus the
    // tie-break bit (bit 20); the carry propagates into the exponent.
    const uint32_t rounded = mant + 0x80000u + ((mant >> 20) & 1u);
    const uint32_t nexp = exp + (rounded >> 23);
    const uint32_t nmant = (rounded & 0x7FFFFFu) >> 20;

    if (exp == 0 || nexp < 121) {  // zero input, or E4M3-subnormal result: flush
        return fp8_e4m3{static_cast<uint8_t>(sign << 7)};
    }
    if (nexp > 135 || (nexp == 135 && nmant == 7)) {  // saturate to max finite
        return fp8_e4m3{static_cast<uint8_t>(0x7Eu | (sign << 7))};
    }

    // FP32 exponent bias 127 -> E4M3 bias 7 (exponent field 1..14).
    const uint32_t ne4 = nexp - 120;
    return fp8_e4m3{static_cast<uint8_t>((sign << 7) | (ne4 << 3) | nmant)};
}

// E4M3 -> float (exact; handles subnormals for reference decoding).
FP8_HOST_DEVICE inline float fp8_to_float(const fp8_e4m3 v) {
    const uint32_t e = (v.data >> 3) & 0xFu;
    const uint32_t m = v.data & 0x7u;
    const float sign = (v.data & 0x80u) ? -1.0f : 1.0f;
    if (e == 0) {  // subnormal: m * 2^-6 * 2^-3 = m * 2^-9
        return sign * static_cast<float>(m) * 0.001953125f;  // 2^-9
    }
    return sign * (1.0f + static_cast<float>(m) * 0.125f) *
           ldexpf(1.0f, static_cast<int>(e) - 7);
}

// ---------------------------------------------------------------------------
// Block-wise casts (DeepGEMM simple FP8 GEMM layout)
// ---------------------------------------------------------------------------

// Cast A (M x K, row-major) to E4M3 with per-128-K-block UE8M0 scales:
//   dst:   (M, K) fp8_e4m3 bytes
//   scales:(M, K / block_k) UE8M0 exponent bytes (bias 127)
template <typename T>
inline void cast_to_fp8_blockwise_a(const T* src, const int M, const int K,
                                    const int block_k,
                                    fp8_e4m3* dst, std::uint8_t* scales) {
    const int num_blocks = K / block_k;
    for (int m = 0; m < M; ++m) {
        for (int kb = 0; kb < num_blocks; ++kb) {
            float amax = 0.0f;
            for (int k = 0; k < block_k; ++k) {
                amax = std::fmax(amax, std::fabs(static_cast<float>(src[m * K + kb * block_k + k])));
            }
            amax = std::fmax(amax, 1e-4f);  // DeepGEMM's per-token cast clamp
            const uint32_t ue = get_ue8m0_sf_exp<fp8_kind::e4m3, float>(amax);
            scales[m * num_blocks + kb] = static_cast<uint8_t>(ue);
            const float sf_inv = get_ue8m0_sf_inv<float>(ue);
            for (int k = 0; k < block_k; ++k) {
                dst[m * K + kb * block_k + k] =
                    fp8_from_float(static_cast<float>(src[m * K + kb * block_k + k]) * sf_inv);
            }
        }
    }
}

// Cast B (K x N, row-major) to E4M3 with per-channel (N) UE8M0 scales:
//   dst:   (K, N) fp8_e4m3 bytes
//   scales:(N,) UE8M0 exponent bytes
template <typename T>
inline void cast_to_fp8_per_channel_b(const T* src, const int K, const int N,
                                      fp8_e4m3* dst, std::uint8_t* scales) {
    for (int n = 0; n < N; ++n) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            amax = std::fmax(amax, std::fabs(static_cast<float>(src[k * N + n])));
        }
        amax = std::fmax(amax, 1e-4f);
        const uint32_t ue = get_ue8m0_sf_exp<fp8_kind::e4m3, float>(amax);
        scales[n] = static_cast<uint8_t>(ue);
        const float sf_inv = get_ue8m0_sf_inv<float>(ue);
        for (int k = 0; k < K; ++k) {
            dst[k * N + n] = fp8_from_float(static_cast<float>(src[k * N + n]) * sf_inv);
        }
    }
}

// Dequantize helpers (reference / validation): inverse of the casts above.
inline void dequantize_blockwise_a(const fp8_e4m3* src, const std::uint8_t* scales,
                                   const int M, const int K, const int block_k,
                                   float* dst) {
    const int num_blocks = K / block_k;
    for (int m = 0; m < M; ++m) {
        for (int kb = 0; kb < num_blocks; ++kb) {
            const float sf = get_ue8m0_sf<float>(scales[m * num_blocks + kb]);
            for (int k = 0; k < block_k; ++k) {
                dst[m * K + kb * block_k + k] =
                    fp8_to_float(src[m * K + kb * block_k + k]) * sf;
            }
        }
    }
}

inline void dequantize_per_channel_b(const fp8_e4m3* src, const std::uint8_t* scales,
                                     const int K, const int N, float* dst) {
    for (int n = 0; n < N; ++n) {
        const float sf = get_ue8m0_sf<float>(scales[n]);
        for (int k = 0; k < K; ++k) {
            dst[k * N + n] = fp8_to_float(src[k * N + n]) * sf;
        }
    }
}

}  // namespace math

#undef FP8_HOST_DEVICE
