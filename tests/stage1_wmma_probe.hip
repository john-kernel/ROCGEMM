// stage1_wmma_probe.hip
// WMMA GEMM: C = alpha * (A @ B) + beta * C using ROCm WMMA (rocwmma) on the
// matrix cores, validated against the CPU reference GEMM in include/math.hpp.
//
// Build:
//   hipcc --offload-arch=gfx1101 -std=c++17 -O2 tests/stage1_wmma_probe.hip \
//         -lamdhip64 -o build/stage1_wmma_probe
// Run:
//   ./build/stage1_wmma_probe [M] [N] [K]
//
// Compared to the stage-0 naive kernel (stage0_probe.hip), the inner product
// is performed by the WMMA matrix cores: each wavefront accumulates a 16x16
// output tile per 16-wide K step, and a 64x64 block is covered by a 4x4 grid
// of wavefronts. See src/kernels/runtime.hip.

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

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

// ---------------------------------------------------------------------------
// Host-side runner: allocates, launches the WMMA kernel, times and validates
// it against the mixed-precision CPU reference (FP32 accumulation).
// ---------------------------------------------------------------------------
template <typename in_t>
bool run_case(const char* name, int M, int N, int K) {
    const std::size_t size_a = static_cast<std::size_t>(M) * K;
    const std::size_t size_b = static_cast<std::size_t>(K) * N;
    const std::size_t size_c = static_cast<std::size_t>(M) * N;

    std::vector<in_t> h_A(size_a);
    std::vector<in_t> h_B(size_b);
    std::vector<float> h_C(size_c);
    std::vector<float> h_ref(size_c);

    math::fill_uniform(h_A.data(), size_a, 0xABCDu);
    math::fill_uniform(h_B.data(), size_b, 0x1234u);
    math::fill_constant(h_C.data(), size_c, 0.0f);
    math::fill_constant(h_ref.data(), size_c, 0.0f);

    // CPU oracle (FP32 accumulation, matching the kernel).
    math::gemm_ref<in_t, float>(M, N, K, 1.0f, h_A.data(), K, h_B.data(), N,
                                0.0f, h_ref.data(), N);

    in_t *d_A, *d_B;
    float* d_C;
    HIP_CHECK(hipMalloc(&d_A, size_a * sizeof(in_t)));
    HIP_CHECK(hipMalloc(&d_B, size_b * sizeof(in_t)));
    HIP_CHECK(hipMalloc(&d_C, size_c * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), size_a * sizeof(in_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), size_b * sizeof(in_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_C, 0, size_c * sizeof(float)));

    // Warm-up: the first launch includes one-time module/context costs.
    if (deep_gemm::gpu_matmul<in_t, float>(d_A, d_B, d_C, M, N, K) != 0) {
        return false;
    }
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));

    const int iters = 20;
    HIP_CHECK(hipEventRecord(t0));
    for (int i = 0; i < iters; ++i) {
        if (deep_gemm::gpu_matmul<in_t, float>(d_A, d_B, d_C, M, N, K) != 0) {
            return false;
        }
    }
    HIP_CHECK(hipEventRecord(t1));
    HIP_CHECK(hipEventSynchronize(t1));

    float ms = 0.f;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));

    HIP_CHECK(hipMemcpy(h_C.data(), d_C, size_c * sizeof(float), hipMemcpyDeviceToHost));

    const double sec = static_cast<double>(ms) / 1e3 / iters;
    const double flops = 2.0 * static_cast<double>(M) * N * K;
    const double tflops = flops / sec / 1e12;

    // The kernel's FP32 accumulation is near-exact; error is dominated by the
    // input quantization (8-bit mantissa for BF16, 10-bit for FP16).
    const float max_err = math::max_abs_error(h_C.data(), h_ref.data(), size_c);
    const float rel_err = math::rel_l2_error(h_C.data(), h_ref.data(), size_c);
    const float tol = std::is_same_v<in_t, hip_bfloat16> ? 0.25f : 0.03f;
    const bool pass = max_err < tol;

    std::printf("=== GEMM %s (WMMA, auto config) ===\n", name);
    std::printf("Shape       : %d x %d x %d (M x N x K)\n", M, N, K);
    std::printf("Config      : %s block tile, 16x16 wavefront tile\n",
                deep_gemm::gpu_matmul_config_desc(M, N, K, sizeof(in_t)));
    std::printf("Time        : %.3f ms/iter\n", sec * 1e3);
    std::printf("Throughput  : %.2f TFLOPS\n", tflops);
    std::printf("Max abs err : %g (tol %g)\n", max_err, tol);
    std::printf("Rel L2 err  : %g\n", rel_err);
    std::printf("Result      : %s\n\n", pass ? "PASS" : "FAIL");

    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    return pass;
}

static void print_device_info() {
    int dev = 0;
    HIP_CHECK(hipGetDevice(&dev));

    hipDeviceProp_t p;
    HIP_CHECK(hipGetDeviceProperties(&p, dev));

    std::printf("=== Device %d ===\n", dev);
    std::printf("Name        : %s\n", p.name);
    std::printf("Arch        : %s\n", p.gcnArchName);
    std::printf("Compute CUs : %d\n", p.multiProcessorCount);
    std::printf("Wavefront   : %d\n", p.warpSize);
    std::printf("L2 cache    : %d KB\n", p.l2CacheSize / 1024);
    std::printf("\n");
}

int main(int argc, char** argv) {
    int M = 512;
    int N = 512;
    int K = 512;

    if (argc > 1) M = std::atoi(argv[1]);
    if (argc > 2) N = std::atoi(argv[2]);
    if (argc > 3) K = std::atoi(argv[3]);

    print_device_info();
    bool ok = true;
    ok &= run_case<__half>("FP16", M, N, K);
    ok &= run_case<hip_bfloat16>("BF16", M, N, K);
    return ok ? 0 : 1;
}
