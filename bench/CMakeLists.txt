include(FetchContent)

FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.8.3
)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(benchmark)

add_executable(tensorfleet_bench
    bench_gemm.cpp
    bench_inference.cpp
)

target_link_libraries(tensorfleet_bench
    PRIVATE
        tensorfleet
        benchmark::benchmark
)

tensorfleet_set_warnings(tensorfleet_bench)
