#include <benchmark/benchmark.h>

#include "tensorfleet/kernels.h"
#include "tensorfleet/tensor.h"

using tensorfleet::DType;
using tensorfleet::Device;
using tensorfleet::Tensor;

static void BM_GEMM_FP32(benchmark::State& state) {
    const int n = static_cast<int>(state.range(0));
    Tensor a({n, n}, DType::kFloat32, Device::kCUDA);
    Tensor b({n, n}, DType::kFloat32, Device::kCUDA);
    Tensor c({n, n}, DType::kFloat32, Device::kCUDA);

    for (auto _ : state) {
        tensorfleet::launch_gemm(static_cast<const float*>(a.data()), static_cast<const float*>(b.data()),
                                 static_cast<float*>(c.data()), n, n, n, 0);
        cudaDeviceSynchronize();
    }
    state.SetItemsProcessed(state.iterations() * 2LL * n * n * n);
}

BENCHMARK(BM_GEMM_FP32)
    ->Arg(512)
    ->Arg(1024)
    ->Arg(2048)
    ->Unit(benchmark::kMicrosecond)
    ->UseRealTime();
