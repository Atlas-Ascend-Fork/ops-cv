/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "allocator_utils.h"
#include "fwk_adpt_struct.h"

using namespace aicpu;

namespace {
const FWKAdapter::ResultSummary* GetSummary(const Tensor* tensor)
{
    return reinterpret_cast<const FWKAdapter::ResultSummary*>(tensor->GetData());
}
} // namespace

// 非空输出：注册 raw/shape 两个指针，校验后逐一释放
TEST(AllocatorUtilsTest, UpdateCheckDeleteRoundtrip)
{
    uint64_t summary[4] = {};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "AllocatorUtilsTest", "AllocatorUtilsTest")
        .Output({"selected_indices", DT_UINT64, {-1}, summary});
    CpuKernelContext context(HOST);
    ASSERT_EQ(context.Init(node_def.get()), KERNEL_STATUS_OK);
    Tensor* output = context.Output(0);
    ASSERT_NE(output, nullptr);
    ASSERT_NE(output->GetData(), nullptr);
    int32_t payload[2] = {42, 43};
    ASSERT_EQ(CpuKernelAllocatorUtils::UpdateOutputDataTensor({2}, DT_INT32, payload, sizeof(payload), output),
              KERNEL_STATUS_OK);
    uint64_t rawPtr = GetSummary(output)->raw_data_ptr;
    uint64_t shapePtr = GetSummary(output)->shape_data_ptr;
    EXPECT_NE(rawPtr, 0U);
    EXPECT_NE(shapePtr, 0U);
    EXPECT_EQ(CpuKernelAllocatorUtils::CheckOutputDataPtr(rawPtr), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelAllocatorUtils::CheckOutputDataPtr(shapePtr), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelAllocatorUtils::DeleteOutputDataPtr(rawPtr), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelAllocatorUtils::CheckOutputDataPtr(rawPtr), KERNEL_STATUS_PARAM_INVALID);
    // 已释放地址再次删除为 no-op，不影响返回值
    EXPECT_EQ(CpuKernelAllocatorUtils::DeleteOutputDataPtr(rawPtr), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelAllocatorUtils::DeleteOutputDataPtr(shapePtr), KERNEL_STATUS_OK);
}

// 空输出：raw_data_ptr 为空，仅注册 shape 指针
TEST(AllocatorUtilsTest, UpdateEmptyOutputRegistersShapeOnly)
{
    uint64_t summary[4] = {};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "AllocatorUtilsTest", "AllocatorUtilsTest")
        .Output({"selected_indices", DT_UINT64, {-1}, summary});
    CpuKernelContext context(HOST);
    ASSERT_EQ(context.Init(node_def.get()), KERNEL_STATUS_OK);
    Tensor* output = context.Output(0);
    ASSERT_NE(output, nullptr);
    int32_t payload = 0;
    ASSERT_EQ(CpuKernelAllocatorUtils::UpdateOutputDataTensor({0}, DT_INT32, &payload, sizeof(payload), output),
              KERNEL_STATUS_OK);
    EXPECT_EQ(GetSummary(output)->raw_data_ptr, 0U);
    uint64_t shapePtr = GetSummary(output)->shape_data_ptr;
    EXPECT_NE(shapePtr, 0U);
    EXPECT_EQ(CpuKernelAllocatorUtils::CheckOutputDataPtr(shapePtr), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelAllocatorUtils::DeleteOutputDataPtr(shapePtr), KERNEL_STATUS_OK);
}

// 参数校验：空 dims / 空 data / 空 output / data_size 超限
TEST(AllocatorUtilsTest, ParamCheckRejectsInvalidInputs)
{
    uint64_t summary[4] = {};
    auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "AllocatorUtilsTest", "AllocatorUtilsTest")
        .Output({"selected_indices", DT_UINT64, {-1}, summary});
    CpuKernelContext context(HOST);
    ASSERT_EQ(context.Init(node_def.get()), KERNEL_STATUS_OK);
    Tensor* output = context.Output(0);
    ASSERT_NE(output, nullptr);
    int32_t payload = 1;
    Tensor* nullOutput = nullptr;
    EXPECT_EQ(CpuKernelAllocatorUtils::UpdateOutputDataTensor({}, DT_INT32, &payload, sizeof(payload), output),
              KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(CpuKernelAllocatorUtils::UpdateOutputDataTensor({1}, DT_INT32, nullptr, sizeof(payload), output),
              KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(CpuKernelAllocatorUtils::UpdateOutputDataTensor({1}, DT_INT32, &payload, sizeof(payload), nullOutput),
              KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(CpuKernelAllocatorUtils::UpdateOutputDataTensor({4}, DT_INT32, &payload, sizeof(payload), output),
              KERNEL_STATUS_INNER_ERROR);
}

// 并发注册/校验/删除：验证 g_allocated_ptr 互斥保护下无数据竞争与 double free
TEST(AllocatorUtilsTest, ConcurrentRegisterCheckDelete)
{
    constexpr int32_t kThreads = 4;
    constexpr int32_t kRounds = 64;
    std::atomic<bool> passed = true;
    std::vector<std::thread> workers;
    for (int32_t t = 0; t < kThreads; t++) {
        workers.emplace_back([&passed]() {
            for (int32_t r = 0; r < kRounds; r++) {
                uint64_t summary[4] = {};
                auto node_def = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
                NodeDefBuilder(node_def.get(), "AllocatorUtilsTest", "AllocatorUtilsTest")
                    .Output({"selected_indices", DT_UINT64, {-1}, summary});
                CpuKernelContext context(HOST);
                if (context.Init(node_def.get()) != KERNEL_STATUS_OK) {
                    passed = false;
                    return;
                }
                Tensor* output = context.Output(0);
                if (output == nullptr) {
                    passed = false;
                    return;
                }
                int32_t payload[3] = {r, r, r};
                if (CpuKernelAllocatorUtils::UpdateOutputDataTensor({3}, DT_INT32, payload, sizeof(payload), output) !=
                    KERNEL_STATUS_OK) {
                    passed = false;
                }
                uint64_t rawPtr = GetSummary(output)->raw_data_ptr;
                uint64_t shapePtr = GetSummary(output)->shape_data_ptr;
                if (CpuKernelAllocatorUtils::CheckOutputDataPtr(rawPtr) != KERNEL_STATUS_OK ||
                    CpuKernelAllocatorUtils::DeleteOutputDataPtr(rawPtr) != KERNEL_STATUS_OK ||
                    CpuKernelAllocatorUtils::DeleteOutputDataPtr(shapePtr) != KERNEL_STATUS_OK) {
                    passed = false;
                }
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    EXPECT_TRUE(passed.load());
}
