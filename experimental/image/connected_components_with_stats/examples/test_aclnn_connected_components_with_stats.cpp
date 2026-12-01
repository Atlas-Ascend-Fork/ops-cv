/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include "acl/acl.h"
#include "aclnn_connected_components_with_stats.h"
namespace {
void Check(int code, const char* operation)
{
    if (code != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed: %d\n", operation, code);
        throw std::runtime_error(operation);
    }
}
struct Buffer {
    void* base = nullptr;
    void* data = nullptr;
    aclTensor* tensor = nullptr;
    size_t bytes = 0;
    Buffer(const std::vector<int64_t>& shape, aclDataType dtype, size_t elementSize)
    {
        std::vector<int64_t> strides(shape.size());
        size_t count = 1;
        for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
            strides[i] = count;
            count *= shape[i];
        }
        bytes = count * elementSize;
        Check(aclrtMalloc(&base, bytes + 128, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate tensor");
        try {
            data = static_cast<uint8_t*>(base) + 64;
            Check(aclrtMemset(base, bytes + 128, 0xa5, bytes + 128), "initialize guards/output");
            tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                     shape.size(), data);
            if (!tensor)
                throw std::runtime_error("aclCreateTensor");
        } catch (...) {
            aclrtFree(base);
            throw;
        }
    }
    ~Buffer()
    {
        if (tensor)
            aclDestroyTensor(tensor);
        if (base)
            aclrtFree(base);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void Guards()
    {
        std::array<uint8_t, 128> guard{};
        Check(aclrtMemcpy(guard.data(), 64, base, 64, ACL_MEMCPY_DEVICE_TO_HOST), "left guard");
        Check(aclrtMemcpy(guard.data() + 64, 64, static_cast<uint8_t*>(data) + bytes, 64, ACL_MEMCPY_DEVICE_TO_HOST),
              "right guard");
        for (auto b : guard)
            if (b != 0xa5)
                throw std::runtime_error("output/input guard corrupted");
    }
};
struct Invocation {
    aclrtStream stream = nullptr;
    aclrtEvent start = nullptr, stop = nullptr;
    void* workspace = nullptr;
    void* workspaceBase = nullptr;
    void WorkspaceGuards(uint64_t bytes)
    {
        if (!workspaceBase)
            return;
        std::array<uint8_t, 1024> guard{};
        Check(aclrtMemcpy(guard.data(), 512, workspaceBase, 512, ACL_MEMCPY_DEVICE_TO_HOST), "workspace left guard");
        Check(aclrtMemcpy(guard.data() + 512, 512, static_cast<uint8_t*>(workspace) + bytes, 512,
                          ACL_MEMCPY_DEVICE_TO_HOST),
              "workspace right guard");
        for (auto b : guard)
            if (b != 0xa5)
                throw std::runtime_error("workspace guard corrupted");
    }
    ~Invocation()
    {
        if (stream)
            aclrtSynchronizeStream(stream);
        if (workspaceBase)
            aclrtFree(workspaceBase);
        if (start)
            aclrtDestroyEvent(start);
        if (stop)
            aclrtDestroyEvent(stop);
        if (stream)
            aclrtDestroyStream(stream);
    }
};
} // namespace
extern "C" int cc_init()
{
    bool initialized = false;
    try {
        Check(aclInit(nullptr), "aclInit");
        initialized = true;
        int32_t physical = -1, user = -1;
        const char* visible = std::getenv("ASCEND_RT_VISIBLE_DEVICES");
        char* tail = nullptr;
        long expected = visible ? std::strtol(visible, &tail, 10) : -1;
        if (!visible || !*visible || !tail || *tail || expected < 0 || expected > INT32_MAX) {
            throw std::runtime_error("set ASCEND_RT_VISIBLE_DEVICES to one authorized physical device");
        }
        uint32_t count = 0;
        Check(aclrtGetDeviceCount(&count), "visible device count");
        Check(aclrtGetPhyDevIdByUserDevId(0, &physical), "user-to-physical");
        Check(aclrtGetUserDevIdByPhyDevId(static_cast<int32_t>(expected), &user), "physical-to-user");
        if (count != 1 || physical != expected || user != 0)
            throw std::runtime_error("visible-device mapping mismatch");
        Check(aclrtSetDevice(0), "select validated user device");
        return 0;
    } catch (const std::exception& e) {
        if (initialized)
            aclFinalize();
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
extern "C" int cc_finalize()
{
    int a = aclrtResetDevice(0), b = aclFinalize();
    return a ? a : b;
}
// All computation goes through the generated ACLNN interface and packaged production kernel.
// Timing returns event interval and H2D+query+launch+sync+D2H wall time, in milliseconds.
extern "C" int cc_run(const uint8_t* x, int64_t h, int64_t w, int64_t connectivity, int32_t* count, int32_t* labels,
                      int32_t* stats, float* centroids, int repeats, float* eventMs, double* endToEndMs)
{
    try {
        if (h < 1 || h > 4096 || w < 1 || w > 4096 || (connectivity != 4 && connectivity != 8) || repeats < 1 || !x ||
            !count || !labels || !stats || !centroids || !eventMs || !endToEndMs) {
            throw std::invalid_argument("invalid runner arguments");
        }
        const int64_t c = 1 + (connectivity == 4 ? (h * w + 1) / 2 : ((h + 1) / 2) * ((w + 1) / 2));
        Buffer input({h, w}, ACL_UINT8, 1), outputCount({1}, ACL_INT32, 4), outputLabels({h, w}, ACL_INT32, 4),
            outputStats({c, 5}, ACL_INT32, 4), outputCentroids({c, 2}, ACL_FLOAT, 4);
        Invocation inv;
        Check(aclrtCreateStream(&inv.stream), "create stream");
        Check(aclrtCreateEvent(&inv.start), "create start event");
        Check(aclrtCreateEvent(&inv.stop), "create stop event");
        uint64_t allocated = 0;
        for (int iteration = 0; iteration < repeats; ++iteration) {
            const auto wallStart = std::chrono::steady_clock::now();
            Check(aclrtMemcpy(input.data, input.bytes, x, input.bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D");
            uint64_t workspaceSize = 0;
            aclOpExecutor* executor = nullptr;
            Check(aclnnConnectedComponentsWithStatsGetWorkspaceSize(input.tensor, connectivity, outputCount.tensor,
                                                                    outputLabels.tensor, outputStats.tensor,
                                                                    outputCentroids.tensor, &workspaceSize, &executor),
                  "workspace query");
            if (workspaceSize != allocated) {
                inv.WorkspaceGuards(allocated);
                if (inv.workspaceBase)
                    Check(aclrtFree(inv.workspaceBase), "free workspace");
                inv.workspace = nullptr;
                inv.workspaceBase = nullptr;
                Check(aclrtMalloc(&inv.workspaceBase, workspaceSize + 1024, ACL_MEM_MALLOC_NORMAL_ONLY),
                      "allocate workspace");
                // Preserve the runtime allocation's alignment. Guard traffic
                // happens on allocation only; warmed iterations reuse storage.
                inv.workspace = static_cast<uint8_t*>(inv.workspaceBase) + 512;
                Check(aclrtMemset(inv.workspaceBase, 512, 0xa5, 512), "initialize workspace left guard");
                Check(aclrtMemset(static_cast<uint8_t*>(inv.workspace) + workspaceSize, 512, 0xa5, 512),
                      "initialize workspace right guard");
                allocated = workspaceSize;
            }
            Check(aclrtRecordEvent(inv.start, inv.stream), "record start");
            Check(aclnnConnectedComponentsWithStats(inv.workspace, workspaceSize, executor, inv.stream),
                  "launch production kernel");
            Check(aclrtRecordEvent(inv.stop, inv.stream), "record stop");
            Check(aclrtSynchronizeStream(inv.stream), "synchronize");
            Check(aclrtEventElapsedTime(eventMs + iteration, inv.start, inv.stop), "elapsed time");
            for (auto pair : {std::make_pair(&outputCount, static_cast<void*>(count)),
                              std::make_pair(&outputLabels, static_cast<void*>(labels)),
                              std::make_pair(&outputStats, static_cast<void*>(stats)),
                              std::make_pair(&outputCentroids, static_cast<void*>(centroids))}) {
                Check(aclrtMemcpy(pair.second, pair.first->bytes, pair.first->data, pair.first->bytes,
                                  ACL_MEMCPY_DEVICE_TO_HOST),
                      "D2H outputs");
            }
            endToEndMs[iteration] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                              wallStart)
                                        .count();
        }
        // Guard checks are outside both reported timing intervals.
        inv.WorkspaceGuards(allocated);
        std::vector<uint8_t> inputCopy(input.bytes);
        Check(aclrtMemcpy(inputCopy.data(), input.bytes, input.data, input.bytes, ACL_MEMCPY_DEVICE_TO_HOST),
              "verify readonly input");
        if (std::memcmp(inputCopy.data(), x, input.bytes))
            throw std::runtime_error("input modified");
        for (Buffer* buffer : {&input, &outputCount, &outputLabels, &outputStats, &outputCentroids})
            buffer->Guards();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cc_run: %s\n", e.what());
        return 1;
    }
}
int main()
{
    if (cc_init())
        return 1;
    const uint8_t image[] = {1, 0, 0, 0, 255, 0, 0, 0, 2};
    int32_t count = 0, labels[9]{}, stats[25]{};
    float centroids[10]{}, event = 0;
    double wall = 0;
    int rc = cc_run(image, 3, 3, 8, &count, labels, stats, centroids, 1, &event, &wall);
    if (!rc && (count != 2 || stats[9] != 3 || labels[0] != labels[4] || labels[4] != labels[8]))
        rc = 1;
    std::printf("ConnectedComponentsWithStats example: %s, K=%d, event_ms=%g\n", rc ? "FAIL" : "PASS", count, event);
    int finalRc = cc_finalize();
    return rc ? rc : finalRc;
}
