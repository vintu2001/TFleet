include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(tensorfleet_tests
    test_tensor.cpp
    test_engine.cpp
    test_engine_linear.cu
    test_kernels.cu
    test_c_api.cpp
    test_memory_pool.cu
    test_nccl_comm.cpp
)

target_link_libraries(tensorfleet_tests
    PRIVATE
        tensorfleet
        GTest::gtest_main
    ZLIB::ZLIB
)

tensorfleet_set_warnings(tensorfleet_tests)

include(GoogleTest)
gtest_discover_tests(tensorfleet_tests)
