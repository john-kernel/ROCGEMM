// stage3_fp8_probe.hip
// FP8 GEMM validation: E4M3 inputs with UE8M0 scales (DeepGEMM simple FP8
// layout -- A block-scaled per 128-K, B per channel), computed on the WMMA
// matrix cores by dequantizing to BF16 during staging.
//
// Note: gfx1101 (RDNA3) has no native FP8 matrix instructions (those are
// CDNA3/gfx94x mxfp8 ops), so this path is functionally complete but not
// FP8-accelerated; it exists to validate the UE8M0 scale machinery and the
// DeepGEMM FP8 API surface.
//
// Validation: the kernel is compared against a CPU GEMM computed from the
// dequantized inputs in FP32. Error is dominated by E4M3 quantization
// (3-bit mantissa), so the tolerance is much looser than for FP16/BF16.
//
// Run: ./build/stage3_fp8_probe [M] [N] [K]   (K must be a multiple of 128)

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../include/fp8.hpp"
#include "../include/math.hpp"
#include "../src/kernels/runtime.hip"

#define HIP_CHECK(expr)                                                        \
    do {                                                                       \
        hipError_t e_ = (expr);                                                \
        if (e_ != hipSuccess) {                                                \
            std::fprintf(stderr, "HIP error: %s\n  at %s:%d\n  in %s\n",       \
                         hipGetErrorString(e_), __FILE__, __LINE__, #expr);    \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

int main(int argc, char** argv) {
    int M = 512;
    int N = 512;
    int K = 512;

    if (argc > 1) M = std::atoi(argv[1]);
    if (argc > 2) N = std::atoi(argv[2]);
    if (argc > 3) K = std::atoi(argv[3]);

    if (M % 16 != 0 || N % 16 != 0 || K % 128 != 0) {
        std::fprintf(stderr, "Need M,N %% 16 == 0 and K %% 128 == 0\n");
        return 1;
    }

    constexpr int kBlockK = 128;  // A scale granularity along K
    const std::size_t size_a = static_cast<std::size_t>(M) * K;
    const std::size_t size_b = static_cast<std::size_t>(K) * N;
    const std::size_t size_c = static_cast<std::size_t>(M) * N;

    // --- host side: quantize FP32 -> E4M3 + UE8M0 scales -------------------
    std::vector<float> h_Af(size_a);
    std::vector<float> h_Bf(size_b);
    math::fill_uniform(h_Af.data(), size_a, 0xABCDu);
    math::fill_uniform(h_Bf.data(), size_b, 0x1234u);

    std::vector<math::fp8_e4m3> h_A8(size_a);
    std::vector<math::fp8_e4m3> h_B8(size_b);
    std::vector<std::uint8_t> h_a_scales(static_cast<std::size_t>(M) * (K / kBlockK));
    std::vector<std::uint8_t> h_b_scales(N);

    math::cast_to_fp8_blockwise_a(h_Af.data(), M, K, kBlockK, h_A8.data(), h_a_scales.data());
    math::cast_to_fp8_per_channel_b(h_Bf.data(), K, N, h_B8.data(), h_b_scales.data());

    // CPU oracle: GEMM on the dequantized inputs (FP32 accumulation).
    std::vector<float> h_Aq(size_a);
    std::vector<float> h_Bq(size_b);
    math::dequantize_blockwise_a(h_A8.data(), h_a_scales.data(), M, K, kBlockK, h_Aq.data());
    math::dequantize_per_channel_b(h_B8.data(), h_b_scales.data(), K, N, h_Bq.data());

    std::vector<float> h_ref(size_c, 0.0f);
    math::gemm_ref<float, float>(M, N, K, 1.0f, h_Aq.data(), K, h_Bq.data(), N,
                                 0.0f, h_ref.data(), N);

    // --- device side --------------------------------------------------------
    math::fp8_e4m3 *d_A8, *d_B8;
    std::uint8_t *d_a_scales, *d_b_scales;
    float* d_C;
    HIP_CHECK(hipMalloc(&d_A8, size_a));
    HIP_CHECK(hipMalloc(&d_B8, size_b));
    HIP_CHECK(hipMalloc(&d_a_scales, h_a_scales.size()));
    HIP_CHECK(hipMalloc(&d_b_scales, h_b_scales.size()));
    HIP_CHECK(hipMalloc(&d_C, size_c * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A8, h_A8.data(), size_a, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B8, h_B8.data(), size_b, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_a_scales, h_a_scales.data(), h_a_scales.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b_scales, h_b_scales.data(), h_b_scales.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_C, 0, size_c * sizeof(float)));

    if (deep_gemm::gpu_matmul_fp8(d_A8, d_B8, d_a_scales, d_b_scales, d_C, M, N, K) != 0) {
        return 1;
    }
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    const int iters = 20;
    HIP_CHECK(hipEventRecord(t0));
    for (int i = 0; i < iters; ++i) {
        deep_gemm::gpu_matmul_fp8(d_A8, d_B8, d_a_scales, d_b_scales, d_C, M, N, K);
    }
    HIP_CHECK(hipEventRecord(t1));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms = 0.f;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));

    std::vector<float> h_C(size_c);
    HIP_CHECK(hipMemcpy(h_C.data(), d_C, size_c * sizeof(float), hipMemcpyDeviceToHost));

    const double sec = static_cast<double>(ms) / 1e3 / iters;
    const double tflops = (2.0 * M * N * K) / sec / 1e12;

    // Error is dominated by BF16 staging rounding; the reference uses the
    // same dequantized inputs, so the kernel should match it closely.
    const float max_err = math::max_abs_error(h_C.data(), h_ref.data(), size_c);
    const float rel_err = math::rel_l2_error(h_C.data(), h_ref.data(), size_c);
    const float tol = 0.05f;
    const bool pass = max_err < tol;

    std::printf("=== GEMM FP8 (E4M3 + UE8M0 scales, WMMA/BF16 dequant) ===\n");
    std::printf("Shape       : %d x %d x %d (M x N x K)\n", M, N, K);
    std::printf("A scales    : per %d-K block, UE8M0\n", kBlockK);
    std::printf("B scales    : per channel, UE8M0\n");
    const char* cfg_desc = M < 256 ? "64x64x32"
                           : M < 512 ? "64x128x32"
                           : N < 512 ? "128x64x32"
                                     : "128x128x32 (8 frags/warp)";
    std::printf("Config      : %s\n", cfg_desc);
    std::printf("Time        : %.3f ms/iter\n", sec * 1e3);
    std::printf("Throughput  : %.2f TFLOPS\n", tflops);
    std::printf("Max abs err : %g (tol %g)\n", max_err, tol);
    std::printf("Rel L2 err  : %g\n", rel_err);
    std::printf("Result      : %s\n\n", pass ? "PASS" : "FAIL");

    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    HIP_CHECK(hipFree(d_A8));
    HIP_CHECK(hipFree(d_B8));
    HIP_CHECK(hipFree(d_a_scales));
    HIP_CHECK(hipFree(d_b_scales));
    HIP_CHECK(hipFree(d_C));
    return pass ? 0 : 1;
}
