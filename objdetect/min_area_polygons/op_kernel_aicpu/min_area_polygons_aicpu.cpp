/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "min_area_polygons_aicpu.h"

#include <cmath>

#include "aicpu/cv_aicpu_register.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* const kMinAreaPolygons = "MinAreaPolygons";

constexpr int32_t kMaxPoints = 20;   // 单个点集最多点数（含闭合点）
constexpr int32_t kInputOffset = 18; // 每行输入 9 个点，每点 2 个坐标
constexpr int32_t kOutputOffset = 8; // 每行输出 4 个角点，每点 2 个坐标
constexpr int32_t kPointNum = 9;
constexpr size_t kInputDims = 2;
constexpr int64_t kInputSecondDim = 18;
constexpr int32_t kRotDims = 2;
constexpr int32_t kRectCornerNum = 4;
constexpr int32_t kCoordinateNum = 2;
constexpr uint32_t kInputs = 1;
constexpr uint32_t kOutputs = 1;
constexpr float kPi = 3.1415926F;
constexpr float kAreaMaxValue = 1e12F;
constexpr float kCoordinateMaxValue = 1e12F;
constexpr float kCoordinateMinValue = -1e12F;

// 最小外接矩形结果数组的 5 个分量：旋转角、xmin、ymin、xmax、ymax
constexpr int32_t kMinBoxAngleIdx = 0;
constexpr int32_t kMinBoxXMinIdx = 1;
constexpr int32_t kMinBoxYMinIdx = 2;
constexpr int32_t kMinBoxXMaxIdx = 3;
constexpr int32_t kMinBoxYMaxIdx = 4;
} // namespace

namespace aicpu {
float MinAreaPolygonsCpuKernel::Cross(const Point& o, const Point& a, const Point& b)
{
    return (a.x - o.x) * (b.y - o.y) - (b.x - o.x) * (a.y - o.y);
}

float MinAreaPolygonsCpuKernel::Dis(const Point& a, const Point& b)
{
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y);
}

void MinAreaPolygonsCpuKernel::Swap1(Point* a, Point* b)
{
    Point temp;
    temp.x = a->x;
    temp.y = a->y;

    a->x = b->x;
    a->y = b->y;

    b->x = temp.x;
    b->y = temp.y;
}

uint32_t MinAreaPolygonsCpuKernel::CheckTensorShape(Tensor* x)
{
    auto xShape = x->GetTensorShape();
    auto xDims = xShape->GetDimSizes();
    if (xDims.size() != kInputDims || xDims[1] != kInputSecondDim) {
        KERNEL_LOG_ERROR("[%s] input pointsets must be 2D and the second dim must be 18, but got dim num [%zu].",
                         kMinAreaPolygons, xDims.size());
        return KERNEL_STATUS_PARAM_INVALID;
    }

    return KERNEL_STATUS_OK;
}

void MinAreaPolygonsCpuKernel::GetMinBox(float* minbox, int32_t nPoints, const float* uniqueAngles, int32_t nUnique,
                                         const float (*convexPoints)[20])
{
    float minArea = kAreaMaxValue;
    for (int32_t i = 0; i < nUnique; ++i) {
        float rot[kRotDims][kRotDims];
        float rotPoints[kRotDims][kMaxPoints];
        rot[0][0] = std::cos(uniqueAngles[i]);
        rot[0][1] = std::sin(uniqueAngles[i]);
        rot[1][0] = -std::sin(uniqueAngles[i]);
        rot[1][1] = std::cos(uniqueAngles[i]);
        // 旋转后的点集
        for (int32_t m = 0; m < kRotDims; ++m) {
            for (int32_t n = 0; n < nPoints; ++n) {
                rotPoints[m][n] = rot[m][0] * convexPoints[0][n] + rot[m][1] * convexPoints[1][n];
            }
        }

        float xmin = kCoordinateMaxValue;
        float xmax = kCoordinateMinValue;
        for (int32_t j = 0; j < nPoints; ++j) {
            if (std::isinf(rotPoints[0][j]) || std::isnan(rotPoints[0][j])) {
                continue;
            }
            xmin = rotPoints[0][j] < xmin ? rotPoints[0][j] : xmin;
            xmax = rotPoints[0][j] > xmax ? rotPoints[0][j] : xmax;
        }

        float ymin = kCoordinateMaxValue;
        float ymax = kCoordinateMinValue;
        for (int32_t j = 0; j < nPoints; ++j) {
            if (std::isinf(rotPoints[1][j]) || std::isnan(rotPoints[1][j])) {
                continue;
            }
            ymin = rotPoints[1][j] < ymin ? rotPoints[1][j] : ymin;
            ymax = rotPoints[1][j] > ymax ? rotPoints[1][j] : ymax;
        }

        float area = (xmax - xmin) * (ymax - ymin);
        if (area < minArea) {
            minArea = area;
            minbox[kMinBoxAngleIdx] = uniqueAngles[i];
            minbox[kMinBoxXMinIdx] = xmin;
            minbox[kMinBoxYMinIdx] = ymin;
            minbox[kMinBoxXMaxIdx] = xmax;
            minbox[kMinBoxYMaxIdx] = ymax;
        }
    }
}

void MinAreaPolygonsCpuKernel::MinBoundingRect(Point* ps, int32_t nPoints, float* minbox)
{
    KERNEL_LOG_INFO("Enter MinAreaPolygonsCpuKernel::MinBoundingRect.");
    float convexPoints[kRotDims][kMaxPoints];
    for (int32_t j = 0; j < nPoints; ++j) {
        convexPoints[0][j] = ps[j].x;
    }
    for (int32_t j = 0; j < nPoints; ++j) {
        convexPoints[1][j] = ps[j].y;
    }

    Point edges[kMaxPoints];
    float edgesAngles[kMaxPoints] = {0};
    float uniqueAngles[kMaxPoints];
    const int32_t nEdges = nPoints - 1;
    int32_t nUnique = 0;

    for (int32_t i = 0; i < nEdges; ++i) {
        edges[i].x = ps[i + 1].x - ps[i].x;
        edges[i].y = ps[i + 1].y - ps[i].y;
    }

    for (int32_t i = 0; i < nEdges; ++i) {
        edgesAngles[i] = std::atan2(static_cast<double>(edges[i].y), static_cast<double>(edges[i].x));
        if (edgesAngles[i] >= 0) {
            edgesAngles[i] = std::fmod(static_cast<double>(edgesAngles[i]), static_cast<double>(kPi) / 2);
        } else {
            edgesAngles[i] = edgesAngles[i] - static_cast<int32_t>(edgesAngles[i] / (kPi / 2) - 1) * (kPi / 2);
        }
    }
    uniqueAngles[0] = edgesAngles[0];
    nUnique += 1;
    for (int32_t i = 1; i < nEdges; ++i) {
        int32_t uniqueFlag = 0;
        for (int32_t j = 0; j < nUnique; ++j) {
            if (edgesAngles[i] == uniqueAngles[j]) {
                uniqueFlag += 1;
            }
        }
        if (uniqueFlag == 0) {
            uniqueAngles[nUnique] = edgesAngles[i];
            nUnique += 1;
        }
    }
    GetMinBox(minbox, nPoints, uniqueAngles, nUnique, convexPoints);
}

int32_t MinAreaPolygonsCpuKernel::JarvisPoints(Point* inPoly, int32_t& nPoly, int32_t maxIndex, Point pMax)
{
    int32_t stack[kMaxPoints];
    Point rightPoint[kMaxPoints];
    Point leftPoint[kMaxPoints];
    int32_t kIndex = 0;
    int32_t top1 = 0;
    int32_t top2 = 0;
    double sign = 0;
    Point pK;
    stack[0] = 0;

    while (kIndex != maxIndex) {
        pK = pMax;
        kIndex = maxIndex;
        for (int32_t i = 1; i < nPoly; ++i) {
            sign = Cross(inPoly[stack[top1]], inPoly[i], pK);
            if ((sign > 0) || ((sign == 0) && (Dis(inPoly[stack[top1]], inPoly[i]) > Dis(inPoly[stack[top1]], pK)))) {
                pK = inPoly[i];
                kIndex = i;
            }
        }
        top1++;
        stack[top1] = kIndex;
    }

    for (int32_t i = 0; i <= top1; ++i) {
        rightPoint[i] = inPoly[stack[i]];
    }

    kIndex = 0;
    stack[0] = 0;
    while (kIndex != maxIndex) {
        pK = pMax;
        kIndex = maxIndex;
        for (int32_t i = 1; i < nPoly; ++i) {
            sign = Cross(inPoly[stack[top2]], inPoly[i], pK);
            if ((sign < 0) || ((sign == 0) && (Dis(inPoly[stack[top2]], inPoly[i]) > Dis(inPoly[stack[top2]], pK)))) {
                pK = inPoly[i];
                kIndex = i;
            }
        }
        top2++;
        stack[top2] = kIndex;
    }

    for (int32_t i = top2 - 1; i >= 0; --i) {
        leftPoint[i] = inPoly[stack[i]];
    }

    for (int32_t i = 0; i <= top1; ++i) {
        inPoly[i] = rightPoint[i];
    }
    for (int32_t i = top1 + 1; i < top1 + top2; ++i) {
        inPoly[i] = leftPoint[top2 - (i - top1)];
    }

    return top1 + top2;
}

void MinAreaPolygonsCpuKernel::Jarvis(Point* inPoly, int32_t& nPoly)
{
    KERNEL_LOG_INFO("Enter MinAreaPolygonsCpuKernel::Jarvis.");
    Point pMax;
    int32_t maxIndex = 0;
    for (int32_t i = 0; i < nPoly; ++i) {
        if (inPoly[i].y < inPoly[0].y || (inPoly[i].y == inPoly[0].y && inPoly[i].x < inPoly[0].x)) {
            Point* j = &(inPoly[0]);
            Point* k = &(inPoly[i]);
            Swap1(j, k);
        }
        if (i == 0) {
            pMax = inPoly[0];
            maxIndex = 0;
        }
        if (inPoly[i].y > pMax.y || (inPoly[i].y == pMax.y && inPoly[i].x > pMax.x)) {
            pMax = inPoly[i];
            maxIndex = i;
        }
    }
    if (maxIndex == 0) {
        maxIndex = 1;
        pMax = inPoly[maxIndex];
    }
    nPoly = JarvisPoints(inPoly, nPoly, maxIndex, pMax);
}

template <typename T>
void MinAreaPolygonsCpuKernel::Findminbox(const T* const p, T* minpoints)
{
    KERNEL_LOG_INFO("Enter MinAreaPolygonsCpuKernel::Findminbox.");
    Point convex[kMaxPoints];
    for (int32_t i = 0; i < kPointNum; ++i) {
        convex[i].x = static_cast<float>(p[i * kCoordinateNum]);
        convex[i].y = static_cast<float>(p[i * kCoordinateNum + 1]);
    }
    int32_t nConvex = kPointNum;
    Jarvis(convex, nConvex);

    Point ps1[kMaxPoints];
    const int32_t n1 = nConvex;
    for (int32_t i = 0; i < n1; ++i) {
        ps1[i].x = convex[i].x;
        ps1[i].y = convex[i].y;
    }
    // 补一个闭合点，使边数为 n1
    ps1[n1].x = convex[0].x;
    ps1[n1].y = convex[0].y;

    float minbbox[kMinBoxYMaxIdx + 1] = {0};
    MinBoundingRect(ps1, n1 + 1, minbbox);
    const float angle = minbbox[kMinBoxAngleIdx];
    const float xmin = minbbox[kMinBoxXMinIdx];
    const float ymin = minbbox[kMinBoxYMinIdx];
    const float xmax = minbbox[kMinBoxXMaxIdx];
    const float ymax = minbbox[kMinBoxYMaxIdx];

    const float cosAngle = std::cos(angle);
    const float sinAngle = std::sin(angle);
    // 旋转矩形按 (xmax,ymin)、(xmin,ymin)、(xmin,ymax)、(xmax,ymax) 顺序输出四个角点
    const float cornerX[kRectCornerNum] = {xmax, xmin, xmin, xmax};
    const float cornerY[kRectCornerNum] = {ymin, ymin, ymax, ymax};
    for (int32_t i = 0; i < kRectCornerNum; ++i) {
        minpoints[i * kCoordinateNum] = static_cast<T>(cornerX[i] * cosAngle - cornerY[i] * sinAngle);
        minpoints[i * kCoordinateNum + 1] = static_cast<T>(cornerX[i] * sinAngle + cornerY[i] * cosAngle);
    }
}

template <typename T>
uint32_t MinAreaPolygonsCpuKernel::DoCompute(CpuKernelContext& ctx)
{
    KERNEL_LOG_INFO("Enter MinAreaPolygonsCpuKernel::DoCompute.");
    Tensor* inputTensor = ctx.Input(0);
    Tensor* outputTensor = ctx.Output(0);
    if (inputTensor == nullptr || outputTensor == nullptr) {
        KERNEL_LOG_ERROR("[%s] input or output tensor is nullptr.", kMinAreaPolygons);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (CheckTensorShape(inputTensor) != KERNEL_STATUS_OK) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    auto inputShape = inputTensor->GetTensorShape();
    auto inputDims = inputShape->GetDimSizes();
    T* inputData = reinterpret_cast<T*>(inputTensor->GetData());
    T* outputData = reinterpret_cast<T*>(outputTensor->GetData());
    if (inputData == nullptr || outputData == nullptr) {
        KERNEL_LOG_ERROR("[%s] input or output data is nullptr.", kMinAreaPolygons);
        return KERNEL_STATUS_PARAM_INVALID;
    }

    for (int64_t index = 0; index < inputDims[0]; ++index) {
        const T* curBox = inputData + index * kInputOffset;
        T* curMinBox = outputData + index * kOutputOffset;
        Findminbox(curBox, curMinBox);
    }

    return KERNEL_STATUS_OK;
}

uint32_t MinAreaPolygonsCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputs, kOutputs), "[%s] check input or output is failed.", kMinAreaPolygons);
    auto pointsets = ctx.Input(0);
    DataType inputDataType = pointsets->GetDataType();
    uint32_t ret = KERNEL_STATUS_OK;
    switch (inputDataType) {
        case DT_FLOAT16:
            ret = DoCompute<Eigen::half>(ctx);
            break;
        case DT_FLOAT:
            ret = DoCompute<float>(ctx);
            break;
        case DT_DOUBLE:
            ret = DoCompute<double>(ctx);
            break;
        default:
            KERNEL_LOG_ERROR("[%s] input pointsets dtype [%s] is not supported.", kMinAreaPolygons,
                             DTypeStr(inputDataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("[%s] kernel compute failed with data type [%s].", kMinAreaPolygons,
                         DTypeStr(inputDataType).c_str());
    }
    return ret;
}

OPS_CV_REGISTER_CPU_KERNELV2(kMinAreaPolygons, MinAreaPolygonsCpuKernel);
} // namespace aicpu
