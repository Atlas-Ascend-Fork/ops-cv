/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_upsample_linear_1d_backward.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化（失败路径回收已申请的runtime资源）
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); aclrtResetDevice(deviceId);
              aclFinalize(); return ret);

    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); aclrtFree(*deviceAddr);
              *deviceAddr = nullptr; return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    void* selfDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* out = nullptr;
    const aclIntArray* outputSize = nullptr;
    const aclIntArray* inputSize = nullptr;
    uint64_t workspaceSize = 0;
    bool runtimeReady = false;
    int64_t finalRet = 0;

    auto ret = Init(deviceId, &stream);
    // Init失败时其内部已回收runtime资源，直接返回即可
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    runtimeReady = true;

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> selfShape = {1, 1, 3};
    std::vector<int64_t> outShape = {1, 1, 6};
    std::vector<float> selfHostData = {1, 2, 3};
    std::vector<float> outHostData = {0, 0, 0, 0, 0, 0};

    do {
        // 创建self aclTensor
        ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
        if (ret != ACL_SUCCESS) {
            finalRet = ret;
            break;
        }

        // 创建out aclTensor
        ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
        if (ret != ACL_SUCCESS) {
            finalRet = ret;
            break;
        }

        std::vector<int64_t> outArraySize = {3};
        outputSize = aclCreateIntArray(outArraySize.data(), outArraySize.size());
        if (outputSize == nullptr) {
            finalRet = ACL_ERROR_INTERNAL_ERROR;
            break;
        }

        std::vector<int64_t> inputArraySize = {1, 1, 6};
        inputSize = aclCreateIntArray(inputArraySize.data(), inputArraySize.size());
        if (inputSize == nullptr) {
            finalRet = ACL_ERROR_INTERNAL_ERROR;
            break;
        }

        // 3. 调用CANN算子库API，需要修改为具体的API名称
        aclOpExecutor* executor = nullptr;
        // 调用aclnnUpsampleLinear1dBackward第一段接口
        ret = aclnnUpsampleLinear1dBackwardGetWorkspaceSize(self, outputSize, inputSize, true, 1.1, out, &workspaceSize,
                                                            &executor);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("aclnnUpsampleLinear1dBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
            finalRet = ret;
            break;
        }
        // 根据第一段接口计算出的workspaceSize申请device内存
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_SUCCESS) {
                LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
                finalRet = ret;
                break;
            }
        }
        // 调用aclnnUpsampleLinear1dBackward第二段接口
        ret = aclnnUpsampleLinear1dBackward(workspaceAddr, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("aclnnUpsampleLinear1dBackward failed. ERROR: %d\n", ret);
            finalRet = ret;
            break;
        }
        // 4. （固定写法）同步等待任务执行结束
        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
            finalRet = ret;
            break;
        }
        // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
        auto size = GetShapeSize(outShape);
        std::vector<float> resultData(size, 0);
        ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                          size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
            finalRet = ret;
            break;
        }
        for (int64_t i = 0; i < size; i++) {
            LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
        }
    } while (0);

    // 6. 释放aclTensor和aclIntArray（成功与失败路径统一回收已申请资源）
    if (self != nullptr) {
        aclDestroyTensor(self);
    }
    if (out != nullptr) {
        aclDestroyTensor(out);
    }
    if (outputSize != nullptr) {
        aclDestroyIntArray(outputSize);
    }
    if (inputSize != nullptr) {
        aclDestroyIntArray(inputSize);
    }

    // 7. 释放device资源（成功与失败路径统一回收已申请资源）
    if (selfDeviceAddr != nullptr) {
        aclrtFree(selfDeviceAddr);
    }
    if (outDeviceAddr != nullptr) {
        aclrtFree(outDeviceAddr);
    }
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    if (runtimeReady) {
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
    }
    return finalRet;
}
