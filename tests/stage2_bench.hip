// stage2_bench.hip
// Tiled WMMA GEMM configuration sweep -- used to tune the dispatch heuristics
// in src/kernels/runtime.hip for this part (30 CUs, gfx1101).
//
// For each Config it times FP16 GEMM at several shapes and validates at the
// smallest one. Also prints the stage-1 simple kernel for reference.
//
// Run: ./build/stage2_bench

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../include/math.hpp"
#include "../src/kernels/gemm_wmma.hip"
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

// Time one config at one shape; validate only when `validate` is true
// (the CPU reference is only affordable at small shapes).
template <typename ConfigT>
bool time_config(const char* name, int M, int N, int K, double* tflops,
                 bool validate) {
    const std::size_t size_a = static_cast<std::size_t>(M) * K;
    const std::size_t size_b = static_cast<std::size_t>(K) * N;
    const std::size_t size_c = static_cast<std::size_t>(M) * N;

    std::vector<__half> h_A(size_a);
    std::vector<__half> h_B(size_b);
    math::fill_uniform(h_A.data(), size_a, 0xABCDu);
    math::fill_uniform(h_B.data(), size_b, 0x1234u);

    std::vector<float> h_ref;
    if (validate) {
        h_ref.resize(size_c, 0.0f);
        math::gemm_ref<__half, float>(M, N, K, 1.0f, h_A.data(), K, h_B.data(), N,
                                      0.0f, h_ref.data(), N);
    }

    __half *d_A, *d_B;
    float* d_C;
    HIP_CHECK(hipMalloc(&d_A, size_a * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_B, size_b * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_C, size_c * sizeof(float)));

    HIP_CHECK(hipMemcpy(d_A, h_A.data(), size_a * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_B, h_B.data(), size_b * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_C, 0, size_c * sizeof(float)));

    if (deep_gemm::gemm::gemm_wmma<__half, float, ConfigT>(d_A, d_B, d_C, M, N, K) != 0) {
        HIP_CHECK(hipFree(d_A));
        HIP_CHECK(hipFree(d_B));
        HIP_CHECK(hipFree(d_C));
        return false;
    }
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    const int iters = 20;
    HIP_CHECK(hipEventRecord(t0));
    for (int i = 0; i < iters; ++i) {
        deep_gemm::gemm::gemm_wmma<__half, float, ConfigT>(d_A, d_B, d_C, M, N, K);
    }
    HIP_CHECK(hipEventRecord(t1));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms = 0.f;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
    const double sec = static_cast<double>(ms) / 1e3 / iters;
    *tflops = (2.0 * M * N * K) / sec / 1e12;

    bool pass = true;
    if (validate) {
        std::vector<float> h_C(size_c);
        HIP_CHECK(hipMemcpy(h_C.data(), d_C, size_c * sizeof(float), hipMemcpyDeviceToHost));
        const float max_err = math::max_abs_error(h_C.data(), h_ref.data(), size_c);
        pass = max_err < 0.03f;
        if (!pass) {
            std::printf("    [%s] VALIDATION FAILED: max abs err %g\n", name, max_err);
        }
    }

    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    HIP_CHECK(hipFree(d_A));
    HIP_CHECK(hipFree(d_B));
    HIP_CHECK(hipFree(d_C));
    return pass;
}

template <typename ConfigT>
void bench(const char* name, int M, int N, int K, bool validate, double* out) {
    const bool ok = time_config<ConfigT>(name, M, N, K, out, validate);
    if (!ok) {
        *out = -1.0;
    }
}

int main() {
    const int shapes[4][3] = {
        {512, 512, 512},
        {2048, 2048, 2048},
        {4096, 4096, 4096},
        {256, 4096, 4096},
    };
    const char* shape_names[4] = {"512^3", "2048^3", "4096^3", "256x4096x4096"};

    // Reference data for validation at 512^3 only; larger shapes are timed
    // without validation (CPU reference would take minutes).
    const int M0 = shapes[0][0], N0 = shapes[0][1], K0 = shapes[0][2];

    std::printf("=== stage2: tiled WMMA GEMM config sweep (FP16) ===\n");
    std::printf("config                  threads  %-12s %-12s %-12s %-16s  valid\n",
                shape_names[0], shape_names[1], shape_names[2], shape_names[3]);

    #define BENCH_CFG(CFG, NAME)                                                \
        do {                                                                     \
            double t[4];                                                         \
            for (int s = 0; s < 4; ++s) {                                        \
                bench<CFG>(NAME, shapes[s][0], shapes[s][1], shapes[s][2],       \
                           s == 0, &t[s]);                                        \
            }                                                                    \
            std::printf("%-22s %5u  %-12.2f %-12.2f %-12.2f %-16.2f  %s\n",      \
                        NAME, CFG::THREADS, t[0], t[1], t[2], t[3],              \
                        t[0] >= 0 ? "ok" : "FAIL");                              \
        } while (0)

    BENCH_CFG(deep_gemm::Cfg_64x64x32, "64x64x32");
    BENCH_CFG(deep_gemm::Cfg_64x128x32, "64x128x32");
    BENCH_CFG(deep_gemm::Cfg_128x64x32, "128x64x32");
    BENCH_CFG(deep_gemm::Cfg_128x128x32, "128x128x32");
    BENCH_CFG(deep_gemm::Cfg_128x128x32_2f, "128x128x32 (8 frags)");
    BENCH_CFG(deep_gemm::Cfg_64x128x64, "64x128x64");
    BENCH_CFG(deep_gemm::Cfg_128x64x64, "128x64x64");

    // Stage-1 simple kernel for reference at 512^3.
    {
        const std::size_t size_a = static_cast<std::size_t>(M0) * K0;
        const std::size_t size_b = static_cast<std::size_t>(K0) * N0;
        const std::size_t size_c = static_cast<std::size_t>(M0) * N0;
        std::vector<__half> h_A(size_a);
        std::vector<__half> h_B(size_b);
        math::fill_uniform(h_A.data(), size_a, 0xABCDu);
        math::fill_uniform(h_B.data(), size_b, 0x1234u);
        __half *d_A, *d_B;
        float* d_C;
        HIP_CHECK(hipMalloc(&d_A, size_a * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_B, size_b * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_C, size_c * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_A, h_A.data(), size_a * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_B, h_B.data(), size_b * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(d_C, 0, size_c * sizeof(float)));
        HIP_CHECK(hipDeviceSynchronize());
        hipEvent_t t0, t1;
        HIP_CHECK(hipEventCreate(&t0));
        HIP_CHECK(hipEventCreate(&t1));
        const int iters = 20;
        HIP_CHECK(hipEventRecord(t0));
        for (int i = 0; i < iters; ++i) {
            deep_gemm::gpu_matmul_simple<__half, float>(d_A, d_B, d_C, M0, N0, K0);
        }
        HIP_CHECK(hipEventRecord(t1));
        HIP_CHECK(hipEventSynchronize(t1));
        float ms = 0.f;
        HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
        const double sec = static_cast<double>(ms) / 1e3 / iters;
        std::printf("%-22s %5u  %-12.2f %-12s %-12s %-16s  %s\n",
                    "simple (stage-1)", 512, (2.0 * M0 * N0 * K0) / sec / 1e12,
                    "-", "-", "-", "ok");
        HIP_CHECK(hipEventDestroy(t0));
        HIP_CHECK(hipEventDestroy(t1));
        HIP_CHECK(hipFree(d_A));
        HIP_CHECK(hipFree(d_B));
        HIP_CHECK(hipFree(d_C));
    }

    return 0;
}
