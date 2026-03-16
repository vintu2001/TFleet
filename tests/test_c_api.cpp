#include <gtest/gtest.h>

#include <cstdint>
#include <limits>

#include "tensorfleet/c_api.h"

TEST(CApiTest, CreateRejectsInvalidArgs) {
    char err[256] = {};
    TFEngineHandle* handle = nullptr;

    EXPECT_EQ(tf_engine_create(nullptr, 0, 0, 1, 1, &handle, err, sizeof(err)), 1);
    EXPECT_NE(std::string(err).find("max_batch_size"), std::string::npos);

    EXPECT_EQ(tf_engine_create(nullptr, 1, 0, 0, 1, &handle, err, sizeof(err)), 1);
    EXPECT_EQ(tf_engine_create(nullptr, 1, 0, 1, 0, &handle, err, sizeof(err)), 1);
}

TEST(CApiTest, InferRejectsInvalidArgsBeforeCudaUse) {
    char err[256] = {};
    int64_t written = 0;
    float in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float out[4] = {};

    EXPECT_EQ(tf_engine_infer_f32(nullptr, in, 2, 2, out, 4, &written, err, sizeof(err)), 1);
    EXPECT_NE(std::string(err).find("must not be null"), std::string::npos);

    TFEngineHandle* fake = reinterpret_cast<TFEngineHandle*>(0x1);
    EXPECT_EQ(tf_engine_infer_f32(fake, in, -1, 2, out, 4, &written, err, sizeof(err)), 1);
    EXPECT_NE(std::string(err).find("must be > 0"), std::string::npos);
}

TEST(CApiTest, InferRejectsRowsColsOverflow) {
    char err[256] = {};
    int64_t written = 0;
    float in[1] = {0.0f};
    float out[1] = {0.0f};

    TFEngineHandle* fake = reinterpret_cast<TFEngineHandle*>(0x1);
    const int64_t big = std::numeric_limits<int64_t>::max();
    EXPECT_EQ(tf_engine_infer_f32(fake, in, big, 2, out, 1, &written, err, sizeof(err)), 1);
    EXPECT_NE(std::string(err).find("overflow"), std::string::npos);
}
