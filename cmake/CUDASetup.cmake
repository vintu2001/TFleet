if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 70;75;80;86;89;90)
endif()

set(_tf_cuda_flags
    --expt-relaxed-constexpr
    -lineinfo
)

if(TENSORFLEET_FAST_MATH)
    list(APPEND _tf_cuda_flags --use_fast_math)
endif()

string(JOIN " " _tf_cuda_flags_joined ${_tf_cuda_flags})
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${_tf_cuda_flags_joined}")
