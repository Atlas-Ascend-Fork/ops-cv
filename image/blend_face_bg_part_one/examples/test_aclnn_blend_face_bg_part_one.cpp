/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// TE: Portions of this code were AI-generated and have been
// technically reviewed for functional accuracy and security

/*!
 * \file test_aclnn_blend_face_bg_part_one.cpp
 * \brief ACLNN two-phase runner for BlendFaceBgPartOne (in-place operator).
 *
 * Generates deterministic inputs with an in-file LCG, runs
 * aclnnBlendFaceBgPartOneGetWorkspaceSize + aclnnBlendFaceBgPartOne, reads back
 * the three in-place accumulator tensors and dumps every raw input/output to
 * <out_dir> together with meta.txt. Precision is judged out of process by
 * tests/check_precision.py against an independent CPU golden.
 *
 * Usage: test_aclnn_blend_face_bg_part_one [case] [out_dir]
 *   case    : one of the CASES names below (default: fp32_w5)
 *   out_dir : output directory (default: ./blend_face_bg_part_one_out)
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

#include "acl/acl.h"
#include "aclnn_blend_face_bg_part_one.h"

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

namespace {

struct Case {
    const char* name;
    int64_t h;
    int64_t w;
    int64_t hOut;
    int64_t wOut;
    int64_t left;
    int64_t top;
    bool uint8Img;
};

const Case kCases[] = {
    {"fp32_w5", 3, 5, 9, 11, 3, 2, false},           {"u8_w5", 3, 5, 9, 11, 3, 2, true},
    {"fp32_w513", 3, 513, 16, 700, 100, 5, false},   {"u8_w513", 3, 513, 16, 700, 100, 5, true},
    {"fp32_w1076", 4, 1076, 12, 1200, 11, 7, false}, {"u8_w1076", 4, 1076, 12, 1200, 11, 7, true},
    {"fp32_w2049", 2, 2049, 8, 2200, 30, 3, false},  {"u8_w2049", 2, 2049, 8, 2200, 30, 3, true},
};
constexpr size_t kCaseCount = sizeof(kCases) / sizeof(kCases[0]);

int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

std::vector<int64_t> StridesOf(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

// Deterministic xorshift32 stream; the checker reads the dumped bytes, so the
// generator never participates in the comparison.
uint32_t NextU32(uint32_t& state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

float NextFloat(uint32_t& state, float low, float high)
{
    const uint32_t raw = NextU32(state) >> 8;
    const float unit = static_cast<float>(raw) / static_cast<float>(1u << 24);
    return low + (high - low) * unit;
}

void FillData(void* data, size_t bytes, bool uint8Img, bool isMask, bool isRect, const Case& c, uint32_t& state)
{
    if (isRect) {
        int32_t* rect = static_cast<int32_t*>(data);
        rect[0] = static_cast<int32_t>(c.left);
        rect[1] = static_cast<int32_t>(c.top);
        rect[2] = static_cast<int32_t>(c.left + c.w);
        rect[3] = static_cast<int32_t>(c.top + c.h);
        return;
    }
    if (uint8Img && !isMask) {
        uint8_t* bytes8 = static_cast<uint8_t*>(data);
        for (size_t i = 0; i < bytes; ++i) {
            bytes8[i] = static_cast<uint8_t>(NextU32(state) & 0xFFu);
        }
        return;
    }
    float* floats = static_cast<float*>(data);
    const size_t count = bytes / sizeof(float);
    for (size_t i = 0; i < count; ++i) {
        if (isMask) {
            floats[i] = NextFloat(state, 0.0f, 1.0f);
        } else {
            floats[i] = NextFloat(state, -8.0f, 8.0f);
        }
    }
}

int CreateDeviceTensor(const std::vector<int64_t>& shape, aclDataType dtype, void** deviceAddr, aclTensor** tensor)
{
    const size_t bytes = static_cast<size_t>(ShapeSize(shape)) *
                         (dtype == ACL_UINT8 ? 1 : (dtype == ACL_INT32 ? sizeof(int32_t) : sizeof(float)));
    auto ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed: %d\n", ret); return -1);
    std::vector<int64_t> strides = StridesOf(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);
    return 0;
}

int CopyToDevice(void* deviceAddr, const void* hostData, size_t bytes)
{
    auto ret = aclrtMemcpy(deviceAddr, bytes, hostData, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("H2D memcpy failed: %d\n", ret); return -1);
    return 0;
}

int CopyFromDevice(void* hostData, void* deviceAddr, size_t bytes)
{
    auto ret = aclrtMemcpy(hostData, bytes, deviceAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("D2H memcpy failed: %d\n", ret); return -1);
    return 0;
}

bool WriteFile(const std::string& path, const void* data, size_t bytes)
{
    FILE* fp = fopen(path.c_str(), "wb");
    if (fp == nullptr) {
        LOG_PRINT("open %s failed\n", path.c_str());
        return false;
    }
    const size_t written = fwrite(data, 1, bytes, fp);
    fclose(fp);
    return written == bytes;
}

const Case* FindCase(const std::string& name)
{
    for (size_t i = 0; i < kCaseCount; ++i) {
        if (name == kCases[i].name) {
            return &kCases[i];
        }
    }
    return nullptr;
}

int RunCase(const Case& c, const std::string& outDir)
{
    const uint32_t seed = 0x9E3779B9u ^ static_cast<uint32_t>(c.h * 131 + c.w);
    uint32_t state = seed;

    // Shapes: face_img (h,w,3), face_rect (4), face_mask (h,w,1), accumulators (h_out,w_out,3).
    const std::vector<int64_t> imgShape = {c.h, c.w, 3};
    const std::vector<int64_t> rectShape = {4};
    const std::vector<int64_t> maskShape = {c.h, c.w, 1};
    const std::vector<int64_t> accShape = {c.hOut, c.wOut, 3};
    const size_t imgBytes = static_cast<size_t>(ShapeSize(imgShape)) * (c.uint8Img ? 1 : sizeof(float));
    const size_t rectBytes = 4 * sizeof(int32_t);
    const size_t maskBytes = static_cast<size_t>(ShapeSize(maskShape)) * sizeof(float);
    const size_t accBytes = static_cast<size_t>(ShapeSize(accShape)) * sizeof(float);

    std::vector<uint8_t> hostImg(imgBytes);
    std::vector<int32_t> hostRect(4);
    std::vector<float> hostMask(ShapeSize(maskShape));
    std::vector<float> hostAccFace(ShapeSize(accShape));
    std::vector<float> hostAccMask(ShapeSize(accShape));
    std::vector<float> hostMaxMask(ShapeSize(accShape));

    FillData(hostImg.data(), imgBytes, c.uint8Img, false, false, c, state);
    FillData(hostRect.data(), rectBytes, c.uint8Img, false, true, c, state);
    FillData(hostMask.data(), maskBytes, c.uint8Img, true, false, c, state);
    // Distinct background streams so an accidental buffer mix is visible.
    for (auto& value : hostAccFace) {
        value = NextFloat(state, -8.0f, 8.0f);
    }
    for (auto& value : hostAccMask) {
        value = NextFloat(state, 0.0f, 8.0f);
    }
    for (auto& value : hostMaxMask) {
        value = NextFloat(state, 0.0f, 2.0f);
    }

    int32_t deviceId = 0;
    const char* devEnv = getenv("TILE_FWK_DEVICE_ID");
    if (devEnv != nullptr) {
        deviceId = atoi(devEnv);
    }
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return -1);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return -1);
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed: %d\n", ret); return -1);

    void* devImg = nullptr;
    void* devRect = nullptr;
    void* devMask = nullptr;
    void* devAccFace = nullptr;
    void* devAccMask = nullptr;
    void* devMaxMask = nullptr;
    aclTensor* tImg = nullptr;
    aclTensor* tRect = nullptr;
    aclTensor* tMask = nullptr;
    aclTensor* tAccFace = nullptr;
    aclTensor* tAccMask = nullptr;
    aclTensor* tMaxMask = nullptr;

    const aclDataType imgDtype = c.uint8Img ? ACL_UINT8 : ACL_FLOAT;
    CHECK_RET(CreateDeviceTensor(imgShape, imgDtype, &devImg, &tImg) == 0, return -1);
    CHECK_RET(CreateDeviceTensor(rectShape, ACL_INT32, &devRect, &tRect) == 0, return -1);
    CHECK_RET(CreateDeviceTensor(maskShape, ACL_FLOAT, &devMask, &tMask) == 0, return -1);
    CHECK_RET(CreateDeviceTensor(accShape, ACL_FLOAT, &devAccFace, &tAccFace) == 0, return -1);
    CHECK_RET(CreateDeviceTensor(accShape, ACL_FLOAT, &devAccMask, &tAccMask) == 0, return -1);
    CHECK_RET(CreateDeviceTensor(accShape, ACL_FLOAT, &devMaxMask, &tMaxMask) == 0, return -1);

    CHECK_RET(CopyToDevice(devImg, hostImg.data(), imgBytes) == 0, return -1);
    CHECK_RET(CopyToDevice(devRect, hostRect.data(), rectBytes) == 0, return -1);
    CHECK_RET(CopyToDevice(devMask, hostMask.data(), maskBytes) == 0, return -1);
    CHECK_RET(CopyToDevice(devAccFace, hostAccFace.data(), accBytes) == 0, return -1);
    CHECK_RET(CopyToDevice(devAccMask, hostAccMask.data(), accBytes) == 0, return -1);
    CHECK_RET(CopyToDevice(devMaxMask, hostMaxMask.data(), accBytes) == 0, return -1);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnBlendFaceBgPartOneGetWorkspaceSize(tImg, tRect, tMask, tAccFace, tAccMask, tMaxMask, &workspaceSize,
                                                  &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBlendFaceBgPartOneGetWorkspaceSize failed: %d\n", ret); return -1);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("workspace malloc failed: %d\n", ret); return -1);
    }

    ret = aclnnBlendFaceBgPartOne(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBlendFaceBgPartOne failed: %d\n", ret); return -1);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed: %d\n", ret); return -1);

    std::vector<float> outFace(ShapeSize(accShape));
    std::vector<float> outMask(ShapeSize(accShape));
    std::vector<float> outMax(ShapeSize(accShape));
    CHECK_RET(CopyFromDevice(outFace.data(), devAccFace, accBytes) == 0, return -1);
    CHECK_RET(CopyFromDevice(outMask.data(), devAccMask, accBytes) == 0, return -1);
    CHECK_RET(CopyFromDevice(outMax.data(), devMaxMask, accBytes) == 0, return -1);

    bool ok = true;
    ok = ok && WriteFile(outDir + "/" + c.name + "_img.bin", hostImg.data(), imgBytes);
    ok = ok && WriteFile(outDir + "/" + c.name + "_rect.bin", hostRect.data(), rectBytes);
    ok = ok && WriteFile(outDir + "/" + c.name + "_mask.bin", hostMask.data(), maskBytes);
    ok = ok && WriteFile(outDir + "/" + c.name + "_acc_face.bin", hostAccFace.data(), accBytes);
    ok = ok && WriteFile(outDir + "/" + c.name + "_acc_mask.bin", hostAccMask.data(), accBytes);
    ok = ok && WriteFile(outDir + "/" + c.name + "_max_mask.bin", hostMaxMask.data(), accBytes);
    ok = ok && WriteFile(outDir + "/" + c.name + "_out_face.bin", outFace.data(), accBytes);
    ok = ok && WriteFile(outDir + "/" + c.name + "_out_mask.bin", outMask.data(), accBytes);
    ok = ok && WriteFile(outDir + "/" + c.name + "_out_max.bin", outMax.data(), accBytes);
    FILE* meta = fopen((outDir + "/" + c.name + "_meta.txt").c_str(), "w");
    if (meta != nullptr) {
        fprintf(meta, "name %s\nh %ld\nw %ld\nh_out %ld\nw_out %ld\nleft %ld\ntop %ld\nimg_dtype %s\n", c.name, c.h,
                c.w, c.hOut, c.wOut, c.left, c.top, c.uint8Img ? "uint8" : "float32");
        fclose(meta);
    } else {
        ok = false;
    }

    aclDestroyTensor(tImg);
    aclDestroyTensor(tRect);
    aclDestroyTensor(tMask);
    aclDestroyTensor(tAccFace);
    aclDestroyTensor(tAccMask);
    aclDestroyTensor(tMaxMask);
    aclrtFree(devImg);
    aclrtFree(devRect);
    aclrtFree(devMask);
    aclrtFree(devAccFace);
    aclrtFree(devAccMask);
    aclrtFree(devMaxMask);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclFinalize();

    if (!ok) {
        LOG_PRINT("dump failed\n");
        return -1;
    }
    LOG_PRINT("CASE %s DONE\n", c.name);
    return 0;
}

} // namespace

int main(int argc, char* argv[])
{
    const std::string caseName = (argc > 1) ? argv[1] : "fp32_w5";
    const std::string outDir = (argc > 2) ? argv[2] : "./blend_face_bg_part_one_out";
    (void)mkdir(outDir.c_str(), 0755);
    const Case* c = FindCase(caseName);
    if (c == nullptr) {
        LOG_PRINT("unknown case %s; available:\n", caseName.c_str());
        for (size_t i = 0; i < kCaseCount; ++i) {
            LOG_PRINT("  %s\n", kCases[i].name);
        }
        return -1;
    }
    return RunCase(*c, outDir) == 0 ? 0 : -1;
}
