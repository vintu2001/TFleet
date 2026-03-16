# TensorFleet

TensorFleet is a C++17/CUDA inference runtime focused on practical performance engineering: stream-aware execution, pooled GPU memory allocation, and deployable CI/CD with Docker + Jenkins.

## Architecture

```mermaid
graph TD
    A[Model File .tflf] --> B[InferenceEngine]
    B --> C[Layer Scheduler]
    C --> D[CUDA Streams + Events]
    C --> E[Kernel Library]
    E --> E1[GEMM FP32]
    E --> E2[GEMM FP16 WMMA]
    E --> E3[ReLU]
    E --> E4[Softmax]
    E --> E5[LayerNorm]
    B --> F[MemoryPool Arena]
    B --> G[NCCL Communicator]
```

## Prerequisites

- CUDA 12.2 toolkit
- CMake 3.24+
- C++17 compiler (GCC 12+ recommended)
- NCCL (optional but recommended)

## Quick Start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Build Options

- `TENSORFLEET_BUILD_TESTS=ON|OFF`
- `TENSORFLEET_BUILD_BENCH=ON|OFF`
- `TENSORFLEET_FAST_MATH=ON|OFF`
- `TENSORFLEET_ENABLE_NCCL=ON|OFF`

## C API

Public C entrypoints are available in [TensorFleet/include/tensorfleet/c_api.h](TensorFleet/include/tensorfleet/c_api.h):

- `tf_engine_create`
- `tf_engine_destroy`
- `tf_engine_load_model`
- `tf_engine_infer_f32`

The C API uses error buffers (`char* + size`) and integer return codes to remain FFI-friendly.

## Model Format (.tflf)

Header:
- 4 bytes magic: `TFLF`
- 4 bytes format version
- 4 bytes number of layers
- 4 bytes flags
- 16 bytes reserved

Each layer:
- 4 bytes layer type (`0=Linear, 1=ReLU, 2=Softmax, 3=LayerNorm`)
- 4 bytes tensor count
- For each tensor:
  - 4 bytes ndim
  - `ndim * 8` bytes shape (`int64`)
  - 4 bytes dtype (`0=FP32, 1=FP16, 2=INT8`)
  - tensor payload bytes

Footer:
- 4 bytes CRC32 over the entire payload before footer

## Benchmarks

```bash
./build/tensorfleet_bench --benchmark_format=console
```

## Docker

```bash
docker build -f docker/Dockerfile -t tensorfleet:dev .
docker run --gpus all --rm tensorfleet:dev
```

## CI/CD

Jenkins pipeline stages:
- Docker image build with cache re-use
- Unit test execution and JUnit archival
- Performance gate from benchmark JSON
- Conditional image push on `main`
