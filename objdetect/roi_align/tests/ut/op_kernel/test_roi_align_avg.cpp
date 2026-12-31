/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cmath>
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_operator.h"

// The SIMT math intrinsics in the CPU simulator are placeholders (even
// isfinite(1.0f) returns false). Bind only this test's scalar math to libm.
namespace NsROIAlign {
using std::isfinite;
using std::isinf;
using std::isnan;
inline float fmaf(float x, float y, float z) { return std::fma(x, y, z); }
inline float fabsf(float x) { return std::fabs(x); }
inline float ceilf(float x) { return std::ceil(x); }
inline float floorf(float x) { return std::floor(x); }
inline float fmaxf(float x, float y) { return std::fmax(x, y); }
inline float fminf(float x, float y) { return std::fmin(x, y); }
} // namespace NsROIAlign

#include "../../../op_kernel/arch35/roi_align_avg_simt.h"

namespace {
using namespace NsROIAlign;

class RoiAlignAvg : public testing::Test {
protected:
    // Direct SIMT launches use the CPU simulator's global grid state.
    void SetUp() override
    {
        block_num = 1;
        set_block_dim(0);
    }

    void TearDown() override
    {
        set_block_dim(savedIndex_);
        block_num = savedCount_;
    }

    template <typename T>
    bool Run(T* features, T* boxes, T* output, const ROIAlignTilingData& data, int32_t* indices = nullptr)
    {
        return TryAvg<T, ROI_ALIGN_MODE_0>(reinterpret_cast<GM_ADDR>(features), reinterpret_cast<GM_ADDR>(boxes),
                                           reinterpret_cast<GM_ADDR>(indices), reinterpret_cast<GM_ADDR>(output), data);
    }

private:
    const int64_t savedCount_ = block_num;
    const int32_t savedIndex_ = static_cast<int32_t>(block_idx);
};

TEST_F(RoiAlignAvg, ImplicitBatchAndExplicitOverride)
{
    float features[] = {3.0f, 7.0f};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::array<float, 7> batchIds{1, -1, 2, -0.5f, nan, inf, 0x1p63f};
    std::array<float, batchIds.size() * COORDS_PER_ROI> boxes{};
    for (size_t n = 0; n < batchIds.size(); ++n) {
        boxes[n * COORDS_PER_ROI + ROI_IDX_BATCH] = batchIds[n];
        boxes[n * COORDS_PER_ROI + ROI_IDX_X2] = 1;
        boxes[n * COORDS_PER_ROI + ROI_IDX_Y2] = 1;
    }
    std::array<float, 7> out{};
    ROIAlignTilingData data{7, 1, 2, 1, 1, 1, 1, 1, 1, 1.0f, 0};
    out.fill(-1);
    ASSERT_TRUE(Run(features, boxes.data(), out.data(), data));
    EXPECT_EQ(out, (std::array<float, 7>{7, 0, 0, 3, 0, 0, 0}));

    int32_t indices[] = {0, 1, 0, -1, 2, 0, 1};
    data.hasRoisN = 1;
    out.fill(-1);
    ASSERT_TRUE(Run(features, boxes.data(), out.data(), data, indices));
    EXPECT_EQ(out, (std::array<float, 7>{3, 7, 3, 0, 0, 3, 7}));
}

TEST_F(RoiAlignAvg, ImplicitBatchIsNotNarrowedToInt32)
{
    float box[] = {0x1p31f, 0, 0, 1, 1};
    EXPECT_EQ(GetBatchIdx(box, nullptr, 0, 0), int64_t{1} << 31);
}

TEST_F(RoiAlignAvg, GroupedTwoRowsAndLastColumn)
{
    // 33 outputs exceed one warp. Channel c has f(x,y) = c + 1 + 2x + 4y.
    constexpr int32_t channels = 33;
    std::array<float, 4 * channels> features{};
    for (int32_t c = 0; c < channels; ++c) {
        for (int32_t i = 0; i < 4; ++i) {
            features[4 * c + i] = static_cast<float>(c + 1 + 2 * i);
        }
    }
    float box[] = {0, 0, 0, 2, 2};
    ROIAlignTilingData data{channels, 1, 1, channels, 2, 2, 1, 1, 2, 1.0f, 0};
    std::array<float, channels> out{};
    ASSERT_TRUE(Run(features.data(), box, out.data(), data));
    for (int32_t c = 0; c < channels; ++c) {
        // Both axes sample 0.5 and 1.5, with the latter clamped to 1.
        EXPECT_FLOAT_EQ(out[c], c + 5.5f);
    }

    // Minimum bin width is one. Half of the x samples exceed width and
    // contribute zero, while the other half use the last column.
    box[1] = 1.5f;
    data.sampleNum = 4;
    ASSERT_TRUE(Run(features.data(), box, out.data(), data));
    for (int32_t c = 0; c < channels; ++c) {
        EXPECT_FLOAT_EQ(out[c], (c + 6.0f) * 0.5f);
    }
}

TEST_F(RoiAlignAvg, ShortOutputOnWidePlane)
{
    constexpr int64_t width = MAX_EXACT_AXIS + 2;
    std::vector<float> plane(width, 0.0f);
    plane[width - 2] = 2.0f;
    plane[width - 1] = 6.0f;
    float box[] = {0, static_cast<float>(width - 2), 0, static_cast<float>(width), 1};
    ROIAlignTilingData data{1, 1, 1, 1, 1, width, 1, 1, 2, 1.0f, 0};
    float out = -1;
    ASSERT_TRUE(Run(plane.data(), box, &out, data));
    EXPECT_FLOAT_EQ(out, 5.0f);
    // The same plane with a 1x1 grid must fall back. Exercise both blocks
    // for 33 outputs, with an invalid batch in the final position.
    constexpr int32_t count = 33;
    data.totalElements = count;
    data.needCoreNum = 2;
    data.sampleNum = 1;
    std::vector<float> rois;
    for (int32_t n = 0; n < count; ++n) {
        rois.insert(rois.end(), {n == count - 1 ? -1.0f : 0.0f, 0, 0, 1, 1});
    }
    plane[0] = 2.0f;
    plane[1] = 6.0f;
    std::array<float, count> results{};
    results.fill(-1);
    block_num = data.needCoreNum;
    for (int32_t block = 0; block < data.needCoreNum; ++block) {
        set_block_dim(block);
        ASSERT_FALSE(Run(plane.data(), rois.data(), results.data(), data));
        Process<float, ROI_ALIGN_POOL_AVG, ROI_ALIGN_MODE_0, ROI_ALIGN_IDX_INT32>(
            reinterpret_cast<GM_ADDR>(plane.data()), reinterpret_cast<GM_ADDR>(rois.data()), nullptr,
            reinterpret_cast<GM_ADDR>(results.data()), &data);
    }
    for (int32_t n = 0; n < count; ++n) {
        EXPECT_FLOAT_EQ(results[n], n == count - 1 ? 0.0f : 4.0f);
    }
}

TEST_F(RoiAlignAvg, HalfFixedAndAdaptiveGrids)
{
    half features[] = {1, 3, 5, 7};
    half box[] = {0, 0, 0, 2, 2};
    ROIAlignTilingData data{1, 1, 1, 1, 2, 2, 1, 1, 0, 1.0f, 0};
    for (int32_t grid : {0, 1, 2, 4}) {
        data.sampleNum = grid;
        half out = -1;
        ASSERT_TRUE(Run(features, box, &out, data));
        EXPECT_FLOAT_EQ(static_cast<float>(out), grid == 1 ? 7.0f : 5.5f) << grid;
    }
    // Exercise double-float accumulation without allocating a huge output.
    half out = -1;
    PoolChannels<half, ROI_ALIGN_MODE_0, 2, true, true>(box, features, &out, 2, 2, 1, 1, 0, 1, 1, 0, 0, 1.0f, 2);
    EXPECT_FLOAT_EQ(static_cast<float>(out), 5.5f);
    out = -1;
    PoolChannels<half, ROI_ALIGN_MODE_0, RUNTIME_GRID, true, true>(box, features, &out, 2, 2, 1, 1, 0, 1, 1, 0, 0, 1.0f,
                                                                   4);
    EXPECT_FLOAT_EQ(static_cast<float>(out), 5.5f);
}
} // namespace
