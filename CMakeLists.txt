cmake_minimum_required(VERSION 3.24)
project(TensorFleet VERSION 0.1.0 LANGUAGES CXX CUDA)

include(CTest)
include(GNUInstallDirs)

option(TENSORFLEET_BUILD_TESTS "Build TensorFleet tests" ON)
option(TENSORFLEET_BUILD_BENCH "Build TensorFleet benchmarks" ON)
option(TENSORFLEET_FAST_MATH "Enable --use_fast_math for CUDA compilation" OFF)
option(TENSORFLEET_ENABLE_NCCL "Enable NCCL communication support" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CUDASetup)
include(CompilerWarnings)

find_package(CUDAToolkit REQUIRED)
find_package(ZLIB REQUIRED)
if(TENSORFLEET_ENABLE_NCCL)
    find_package(NCCL)
endif()

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/include/tensorfleet/version.h.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/tensorfleet/version.h"
    @ONLY
)

add_subdirectory(src)

if(TENSORFLEET_BUILD_TESTS)
    add_subdirectory(tests)
endif()

if(TENSORFLEET_BUILD_BENCH)
    add_subdirectory(bench)
endif()

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/tensorfleet"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/generated/tensorfleet/version.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/tensorfleet"
)

install(EXPORT TensorFleetTargets
    FILE TensorFleetTargets.cmake
    NAMESPACE TensorFleet::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/TensorFleet"
)

include(CMakePackageConfigHelpers)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/TensorFleetConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/TensorFleetConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/TensorFleet"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/TensorFleetConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/TensorFleetConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/TensorFleetConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/TensorFleet"
)
