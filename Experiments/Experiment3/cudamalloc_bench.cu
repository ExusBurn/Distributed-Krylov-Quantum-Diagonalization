// Experiment 3: cudaMalloc / cudaFree latency against request size.
//
// The original emulator allocates and frees its measurement buffers inside the H(k) loop:
// per bond and Pauli term two full statevectors (2^(nQ+1) double2), two half-size system
// buffers (2^nQ double2) and two reduction scalars. This program times exactly those
// requests for nQ = NQ_MIN..NQ_MAX, so that the 15-qubit step and the large-nQ cost can be
// read off directly instead of inferred from run times.
//
// Output (stdout, CSV): nQ, buffer, bytes, reps, malloc_us_median, free_us_median, pair_us_median,
// and per nQ one line "pattern" with the cost of all allocations of one Krylov index,
// 3 (nQ-1) x (2 full + 2 half + 2 scalar pairs), in microseconds in the pair_us_median column.
//
// Build:  nvcc -std=c++17 -O2 -arch=sm_86 cudamalloc_bench.cu -o cudamalloc_bench   (A5000)
//         nvcc -std=c++17 -O2 -arch=sm_80 cudamalloc_bench.cu -o cudamalloc_bench   (A100)
// Run:    ./cudamalloc_bench [NQ_MIN] [NQ_MAX] [REPS]

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    exit(1); } } while (0)

using Clock = std::chrono::steady_clock;

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct Timing { double malloc_us, free_us, pair_us; };

// Time REPS allocate/free pairs of one size. The device is synchronised before each call,
// so every timing covers one call only.
static Timing time_pairs(size_t bytes, int reps) {
    std::vector<double> tm, tf, tp;
    for (int r = 0; r < reps + 1; ++r) {           // first pair is a warm-up, not recorded
        void *p = nullptr;
        CHECK(cudaDeviceSynchronize());
        auto t0 = Clock::now();
        CHECK(cudaMalloc(&p, bytes));
        auto t1 = Clock::now();
        CHECK(cudaFree(p));
        auto t2 = Clock::now();
        if (r == 0) continue;
        double m = std::chrono::duration<double, std::micro>(t1 - t0).count();
        double f = std::chrono::duration<double, std::micro>(t2 - t1).count();
        tm.push_back(m); tf.push_back(f); tp.push_back(m + f);
    }
    return {median(tm), median(tf), median(tp)};
}

int main(int argc, char **argv) {
    int nq_min = argc > 1 ? atoi(argv[1]) : 10;
    int nq_max = argc > 2 ? atoi(argv[2]) : 28;
    int reps   = argc > 3 ? atoi(argv[3]) : 21;

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    CHECK(cudaFree(0));                            // create the context before timing
    fprintf(stderr, "GPU: %s, %.1f GiB\n", prop.name, prop.totalGlobalMem / 1073741824.0);

    printf("nQ,buffer,bytes,reps,malloc_us_median,free_us_median,pair_us_median\n");
    for (int nq = nq_min; nq <= nq_max; ++nq) {
        size_t full = (size_t(1) << (nq + 1)) * 16;    // ancilla-extended statevector
        size_t half = (size_t(1) << nq) * 16;          // system buffer
        size_t scal = sizeof(double);                  // reduction scalar
        int r = nq >= 26 ? std::max(5, reps / 4) : reps;
        Timing tF = time_pairs(full, r), tH = time_pairs(half, r), tS = time_pairs(scal, r);
        printf("%d,full,%zu,%d,%.2f,%.2f,%.2f\n", nq, full, r, tF.malloc_us, tF.free_us, tF.pair_us);
        printf("%d,half,%zu,%d,%.2f,%.2f,%.2f\n", nq, half, r, tH.malloc_us, tH.free_us, tH.pair_us);
        printf("%d,scalar,%zu,%d,%.2f,%.2f,%.2f\n", nq, scal, r, tS.malloc_us, tS.free_us, tS.pair_us);
        double per_k_ms = 3.0 * (nq - 1) * (2 * tF.pair_us + 2 * tH.pair_us + 2 * tS.pair_us) / 1000.0;
        printf("%d,pattern,0,%d,0,0,%.3f\n", nq, r, per_k_ms * 1000.0);
        fprintf(stderr, "nQ=%2d  full pair %10.1f us  half pair %10.1f us  per Krylov index %10.2f ms\n",
                nq, tF.pair_us, tH.pair_us, per_k_ms);
        fflush(stdout);
    }
    return 0;
}
