#include <benchmark/benchmark.h>

#include "tensorfleet/engine.h"
#include "tensorfleet/tensor.h"

using tensorfleet::DType;
using tensorfleet::Device;
using tensorfleet::InferenceEngine;
using tensorfleet::Tensor;

static void BM_Engine_Infer(benchmark::State& state) {
    InferenceEngine::Config cfg;
    InferenceEngine engine(cfg);

    Tensor input({state.range(0), state.range(1)}, DType::kFloat32, Device::kCUDA);
    for (auto _ : state) {
        benchmark::DoNotOptimize(input.data());
    }
}

BENCHMARK(BM_Engine_Infer)->Args({32, 1024})->Args({64, 1024});
BENCHMARK_MAIN();
