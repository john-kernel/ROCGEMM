// stage1_math_probe.hip
// Smoke test for the DeepGEMM math ops ported in include/math.hpp (Part 2).
//
// Runs a single 128-thread block (4 wave32 wavefronts) that exercises:
//   lane_idx / warp_idx, warp_inclusive_sum, cta_exclusive_sum (with total),
//   warp_reduce_sum / warp_reduce_max, swap, fma2, fast_rcp, and the UE8M0
//   scale-factor helpers. Each thread ORs a bit into a flag word for every
//   check that passes; the host requires all bits set.
//
// Build (see build.sh):
//   hipcc --offload-arch=gfx1101 -std=c++17 -O2 tests/stage1_math_probe.hip \
//         -lamdhip64 -o build/stage1_math_probe

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../include/math.hpp"

#define HIP_CHECK(expr)                                                        \
    do {                                                                       \
        hipError_t e_ = (expr);                                                \
        if (e_ != hipSuccess) {                                                \
            std::fprintf(stderr, "HIP error: %s\n  at %s:%d\n  in %s\n",       \
                         hipGetErrorString(e_), __FILE__, __LINE__, #expr);    \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// Compile-time checks of the constexpr / pure host/device ops.
static_assert(math::constexpr_ceil_div(7, 3) == 3, "constexpr_ceil_div");
static_assert(math::constexpr_align(33, 8) == 40, "constexpr_align");
static_assert(math::constexpr_gcd(12, 18) == 6, "constexpr_gcd");
static_assert(math::constexpr_min(3, 7) == 3, "constexpr_min");

constexpr uint32_t kNumThreads = 128;
constexpr uint32_t kFlagLanes = kNumThreads;
constexpr uint32_t kFlagUE8M0 = kNumThreads;

__global__ void math_smoke_kernel(uint32_t* flags) {
    const uint32_t tid = threadIdx.x;  // 0..127
    const uint32_t lane = math::lane_idx();
    const uint32_t widx = math::warp_idx();
    uint32_t ok = 0;

    // --- lane/warp indexing (32-lane groups) ---
    if (lane == tid % 32 && widx == tid / 32) {
        ok |= 1u << 0;
    }

    // --- warp_inclusive_sum: sum of 1..lane+1 ---
    const uint32_t v = lane + 1;
    const uint32_t incl = math::warp_inclusive_sum(v, lane);
    if (incl == (lane + 1) * (lane + 2) / 2) {
        ok |= 1u << 1;
    }

    // --- cta_exclusive_sum over all 128 threads with value tid + 1 ---
    __shared__ uint32_t warp_sums[kNumThreads / 32];
    uint32_t total = 0;
    const uint32_t excl = math::cta_exclusive_sum<kNumThreads>(tid + 1, warp_sums, total);
    if (excl == tid * (tid + 1) / 2) {
        ok |= 1u << 2;
    }
    if (total == kNumThreads * (kNumThreads + 1) / 2) {
        ok |= 1u << 3;
    }

    // --- warp reductions within 32 lanes ---
    if (math::warp_reduce_sum<32>(v) == 32 * 33 / 2) {
        ok |= 1u << 4;
    }
    if (math::warp_reduce_max<32>(v) == 32) {
        ok |= 1u << 5;
    }

    // --- swap ---
    uint32_t x = 7, y = 9;
    math::swap(x, y);
    if (x == 9 && y == 7) {
        ok |= 1u << 6;
    }

    // --- fma2 ---
    const float2 a = {2.0f, 3.0f}, b = {4.0f, 5.0f}, c = {1.0f, 1.0f};
    const float2 f = math::fma2(a, b, c);
    if (f.x == 9.0f && f.y == 16.0f) {
        ok |= 1u << 7;
    }

    // --- fast_rcp (v_rcp_f32: approx, ~1 ulp) ---
    const float r = math::fast_rcp(4.0f);
    if (r > 0.2499f && r < 0.2501f) {
        ok |= 1u << 8;
    }

    // --- UE8M0 scale-factor helpers (thread 0 only) ---
    uint32_t u8ok = 0;
    if (tid == 0) {
        // 448 = 1.75 * 2^8 is the max finite E4M3 value; its UE8M0 exponent is
        // 127 (scale 2^0), since 448 * 1.0 <= 448.
        if (math::get_ue8m0_sf_exp<math::fp8_kind::e4m3, float>(448.0f) == 127) {
            u8ok |= 1u << 0;
        }
        // amax clamped to 1e-4 gives the minimum SF exponent (scale 2^-22).
        if (math::get_ue8m0_sf_exp<math::fp8_kind::e4m3, float>(1e-4f) == 105) {
            u8ok |= 1u << 1;
        }
        // sf_inv of exponent 127 must be exactly 2^0 = 1.0.
        const float inv = math::get_ue8m0_sf_inv<float>(127);
        if (inv == 1.0f) {
            u8ok |= 1u << 2;
        }
        // sf (forward scale) must be the exact reciprocal: sf(119) = 2^-8.
        if (math::get_ue8m0_sf<float>(119) == 0.00390625f &&
            math::get_ue8m0_sf<float>(127) == 1.0f) {
            u8ok |= 1u << 3;
        }
        // E2M1 with amax 1.0 -> scale 2^-2 (1.0 / 2^-2 = 4 <= 6 = 1.5 * 2^2).
        if (math::get_ue8m0_sf_exp<math::fp8_kind::e2m1, float>(1.0f) == 125) {
            u8ok |= 1u << 4;
        }
    }

    flags[tid] = ok;
    if (tid == 0) {
        flags[kFlagUE8M0] = u8ok;
    }
}

int main() {
    constexpr uint32_t kAllLaneChecks = (1u << 9) - 1;  // bits 0..8
    constexpr uint32_t kAllUE8M0Checks = (1u << 5) - 1;

    std::vector<uint32_t> h_flags(kFlagUE8M0 + 1, 0);
    uint32_t* d_flags = nullptr;
    HIP_CHECK(hipMalloc(&d_flags, h_flags.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_flags, 0, h_flags.size() * sizeof(uint32_t)));

    math_smoke_kernel<<<1, kNumThreads>>>(d_flags);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    HIP_CHECK(hipMemcpy(h_flags.data(), d_flags, h_flags.size() * sizeof(uint32_t),
                        hipMemcpyDeviceToHost));

    bool pass = true;
    for (uint32_t i = 0; i < kNumThreads; ++i) {
        if (h_flags[i] != kAllLaneChecks) {
            std::printf("thread %u: flags 0x%x (expected 0x%x)\n", i, h_flags[i],
                        kAllLaneChecks);
            pass = false;
        }
    }
    if (h_flags[kFlagUE8M0] != kAllUE8M0Checks) {
        std::printf("ue8m0: flags 0x%x (expected 0x%x)\n", h_flags[kFlagUE8M0],
                    kAllUE8M0Checks);
        pass = false;
    }

    std::printf("=== DeepGEMM math port smoke test (%u threads) ===\n", kNumThreads);
    std::printf("lane/warp indexing       : %s\n", pass ? "ok" : "check");
    std::printf("warp_inclusive_sum       : %s\n", pass ? "ok" : "check");
    std::printf("cta_exclusive_sum(+total): %s\n", pass ? "ok" : "check");
    std::printf("warp_reduce_sum/max      : %s\n", pass ? "ok" : "check");
    std::printf("swap / fma2 / fast_rcp   : %s\n", pass ? "ok" : "check");
    std::printf("ue8m0 sf_exp / sf_inv    : %s\n", pass ? "ok" : "check");
    std::printf("Result                   : %s\n", pass ? "PASS" : "FAIL");

    HIP_CHECK(hipFree(d_flags));
    return pass ? 0 : 1;
}
