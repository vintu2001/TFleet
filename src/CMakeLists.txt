set(TENSORFLEET_SOURCES
    c_api.cpp
    tensor.cpp
    engine.cpp
    memory_pool.cu
    nccl_comm.cpp
    kernels/gemm.cu
    kernels/gemm_fp16.cu
    kernels/add_bias.cu
    kernels/relu.cu
    kernels/softmax.cu
    kernels/layernorm.cu
)

add_library(tensorfleet SHARED ${TENSORFLEET_SOURCES})
add_library(TensorFleet::tensorfleet ALIAS tensorfleet)

target_compile_definitions(tensorfleet PRIVATE TENSORFLEET_BUILDING_DLL)

target_include_directories(tensorfleet
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/generated>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(tensorfleet
    PUBLIC
        CUDA::cudart
    PRIVATE
        CUDA::cublas
        CUDA::nvToolsExt
        ZLIB::ZLIB
)

if(TENSORFLEET_ENABLE_NCCL AND NCCL_FOUND)
    target_compile_definitions(tensorfleet PRIVATE TENSORFLEET_HAS_NCCL=1)
    target_link_libraries(tensorfleet PRIVATE NCCL::NCCL)
else()
    target_compile_definitions(tensorfleet PRIVATE TENSORFLEET_HAS_NCCL=0)
endif()

set_target_properties(tensorfleet PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

tensorfleet_set_warnings(tensorfleet)

install(TARGETS tensorfleet
    EXPORT TensorFleetTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
