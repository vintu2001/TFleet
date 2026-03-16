FROM nvidia/cuda:12.2.0-devel-ubuntu22.04 AS builder

RUN apt-get update && apt-get install -y \
    g++-12 \
    python3 \
    python3-pip \
    libnccl-dev \
    libnccl2 \
    libgtest-dev \
    libz-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir cmake

WORKDIR /src
COPY . .

RUN cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90" \
    -DCMAKE_CXX_COMPILER=g++-12 && \
    cmake --build build -j$(nproc) && \
    cd build && ctest --output-on-failure

FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y libnccl2 && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/build/src/libtensorfleet.so /usr/local/lib/
COPY --from=builder /src/build/bench/tensorfleet_bench /usr/local/bin/
COPY --from=builder /src/build/tests/tensorfleet_tests /usr/local/bin/
COPY --from=builder /src/include/ /usr/local/include/

RUN ldconfig

HEALTHCHECK CMD tensorfleet_bench --benchmark_list_tests || exit 1
ENTRYPOINT ["tensorfleet_bench"]
