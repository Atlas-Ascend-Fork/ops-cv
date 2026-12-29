/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rotated_nms_aicpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "aicpu/cv_aicpu_register.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"

namespace {
const char* const kRotatedNms = "RotatedNMS";

// 输入槽位：0 为 boxes，其余槽位按语义命名
constexpr int64_t kScoresIdx = 1;
// 输出槽位：0 为 selected_detections，其余槽位按语义命名
constexpr int64_t kKeepIndicesIdx = 1;

constexpr uint32_t kInputs = 3;
constexpr uint32_t kOutputs = 2;
constexpr int64_t kBoxInfoLen = 5; // 每个旋转框由 (x, y, w, h, angle) 五个分量描述

// 旋转框分量下标，mode 为 0 时按 (x, y, w, h, angle) 解析
constexpr int32_t kIndexX = 0;
constexpr int32_t kIndexY = 1;
constexpr int32_t kIndexW = 2;
constexpr int32_t kIndexH = 3;
constexpr int32_t kIndexAngle = 4;
// 旋转框分量下标，mode 为 1 时按 (x1, y1, x2, y2, angle) 解析
constexpr int32_t kIndexX1 = 0;
constexpr int32_t kIndexY1 = 1;
constexpr int32_t kIndexX2 = 2;
constexpr int32_t kIndexY2 = 3;

// 旋转矩形四个顶点的下标
constexpr int32_t kPointLu = 0;
constexpr int32_t kPointRu = 1;
constexpr int32_t kPointLd = 2;
constexpr int32_t kPointRd = 3;
constexpr int32_t kPointNum = 4;

// 两个旋转矩形最多产生 4 * 4 + 4 + 4 个交点
constexpr int32_t kTotalInterPoints = 24;

struct RectInfo {
    float cx = 0.0F; // 中心点 x
    float cy = 0.0F; // 中心点 y
    float w = 0.0F;  // 宽
    float h = 0.0F;  // 高
    float angle = 0.0F;
    float size = 0.0F; // 面积

    void SetInfo(const float* data)
    {
        cx = data[kIndexX];
        cy = data[kIndexY];
        w = data[kIndexW];
        h = data[kIndexH];
        angle = data[kIndexAngle];
        size = w * h;
    }

    void SetInfoWithXY(const float* data)
    {
        // 输入为 (x1, y1, x2, y2, angle) 且角度逆时针
        cx = (data[kIndexX1] + data[kIndexX2]) * 0.5F;
        cy = (data[kIndexY1] + data[kIndexY2]) * 0.5F;
        w = data[kIndexX2] - data[kIndexX1];
        h = data[kIndexY2] - data[kIndexY1];
        angle = -data[kIndexAngle];
        size = w * h;
    }
};

struct Point2f {
    float x = 0.0F;
    float y = 0.0F;

    Point2f() = default;
    Point2f(float a, float b) : x(a), y(b) {}

    Point2f operator-(const Point2f& r) const { return Point2f(x - r.x, y - r.y); }

    Point2f operator+(const Point2f& r) const { return Point2f(x + r.x, y + r.y); }

    Point2f operator*(float r) const { return Point2f(x * r, y * r); }
};

bool SortScorePairDescend(const std::pair<float, int32_t>& pair1, const std::pair<float, int32_t>& pair2)
{
    return pair1.first > pair2.first;
}

void Rect2Points(const RectInfo& rect, std::vector<Point2f>& pts, bool isAngle)
{
    // M_PI / 180 = 0.01745329251994329577
    constexpr double kAngleToRadian = 0.01745329252;
    double theta = rect.angle;
    if (isAngle) {
        theta *= kAngleToRadian;
    }
    const float b = std::cos(theta) / 2;
    const float a = std::sin(theta) / 2;

    const float ah = a * rect.h;
    const float bh = b * rect.h;
    const float aw = a * rect.w;
    const float bw = b * rect.w;
    const float ahADDbw = ah + bw;
    const float bhSUBaw = bh - aw;
    const float ahSUBbw = ah - bw;
    const float bhADDaw = bh + aw;
    pts[kPointLu].x = rect.cx - ahADDbw;
    pts[kPointLu].y = rect.cy + bhSUBaw;
    pts[kPointRu].x = rect.cx + ahSUBbw;
    pts[kPointRu].y = rect.cy - bhADDaw;
    pts[kPointLd].x = rect.cx + ahADDbw;
    pts[kPointLd].y = rect.cy - bhSUBaw;
    pts[kPointRd].x = rect.cx - ahSUBbw;
    pts[kPointRd].y = rect.cy + bhADDaw;
}

float Cross2d(const Point2f& p1, const Point2f& p2) { return p1.x * p2.y - p1.y * p2.x; }

float VecDot(const Point2f& p) { return p.x * p.x + p.y * p.y; }

float VecDot(const Point2f& p1, const Point2f& p2) { return p1.x * p2.x + p1.y * p2.y; }

float TriangleArea(const Point2f& a, const Point2f& b, const Point2f& c)
{
    return ((a.x - c.x) * (b.y - c.y) - (a.y - c.y) * (b.x - c.x));
}

float ContourArea(const std::vector<Point2f>& interPts, int32_t num)
{
    float area = 0.0F;
    for (int32_t i = 0; i < num - 1; i++) {
        area += std::fabs(TriangleArea(interPts[0], interPts[i], interPts[i + 1]));
    }
    return area * 0.5F;
}

bool IsSameRect(const std::vector<Point2f>& pts1, const std::vector<Point2f>& pts2)
{
    constexpr float kSamePointEps = 0.00001F;
    for (int32_t i = 0; i < kPointNum; i++) {
        if (std::fabs(pts1[i].x - pts2[i].x) > kSamePointEps || std::fabs(pts1[i].y - pts2[i].y) > kSamePointEps) {
            return false;
        }
    }
    return true;
}

void CalculateVertices(const std::vector<Point2f>& curPts, const std::vector<Point2f>& otherPts,
                       const std::vector<Point2f>& otherVec, std::vector<Point2f>& interPts, int32_t& num)
{
    const auto& AB = otherVec[0];
    const auto& DA = otherVec[3];
    const auto ABdotAB = VecDot(AB);
    const auto ADdotAD = VecDot(DA);
    for (int32_t i = 0; i < kPointNum; i++) {
        // 设 ABCD 为矩形，P 为待判断点，P 在矩形内当且仅当 P 在 AB 和 AD 上的投影均落在对应边上
        const auto AP = curPts[i] - otherPts[0];
        const auto APdotAB = VecDot(AP, AB);
        const auto APdotAD = -VecDot(AP, DA);
        if ((APdotAB >= 0) && (APdotAD >= 0) && (APdotAB <= ABdotAB) && (APdotAD <= ADdotAD)) {
            interPts[num++] = curPts[i];
        }
    }
}

bool CalcLineIntersection(const Point2f& p1, const Point2f& p2, const Point2f& q1, const Point2f& q2, Point2f& result)
{
    // 线段 p1->p2 与 q1->q2 的交点：p1 + (p2 - p1) * t1，其中 t1 取值范围为 [0, 1]
    const Point2f vec1 = p2 - p1;
    const Point2f vec2 = q2 - q1;
    const float det = Cross2d(vec2, vec1);
    // 与源实现保持一致：|det| 不超过该阈值时视为平行，不计算交点
    constexpr float kDetEps = 1e-14F;
    if (std::fabs(det) <= kDetEps) {
        return false;
    }
    const Point2f vec12 = q1 - p1;
    const float t1 = Cross2d(vec2, vec12) / det;
    const float t2 = Cross2d(vec1, vec12) / det;
    if (t1 < 0.0F || t1 > 1.0F || t2 < 0.0F || t2 > 1.0F) {
        return false;
    }
    result = p1 + vec1 * t1;
    return true;
}

int32_t CalculateIntersection(const std::vector<Point2f>& pts1, const std::vector<Point2f>& pts2,
                              std::vector<Point2f>& interPts)
{
    std::vector<Point2f> vec1(kPointNum);
    std::vector<Point2f> vec2(kPointNum);
    for (int32_t i = 0; i < kPointNum; i++) {
        const int32_t iNext = (i + 1) & 0x3;
        vec1[i] = pts1[iNext] - pts1[i];
        vec2[i] = pts2[iNext] - pts2[i];
    }

    // 依次计算四条边与另一矩形四条边的交点
    int32_t num = 0;
    Point2f interPoint;
    for (int32_t i = 0; i < kPointNum; i++) {
        for (int32_t j = 0; j < kPointNum; j++) {
            const int32_t iNext = (i + 1) & 0x3;
            const int32_t jNext = (j + 1) & 0x3;
            if (CalcLineIntersection(pts1[i], pts1[iNext], pts2[j], pts2[jNext], interPoint)) {
                interPts[num++] = interPoint;
            }
        }
    }
    // 检查 pts1 的顶点是否落在 pts2 内，以及 pts2 的顶点是否落在 pts1 内
    CalculateVertices(pts1, pts2, vec2, interPts, num);
    CalculateVertices(pts2, pts1, vec1, interPts, num);
    return num;
}

int32_t ConvexHullGraham(const std::vector<Point2f>& interPts, int32_t num, std::vector<Point2f>& orderedPts)
{
    // Step 1: 找到 y 最小的点，若 y 相同则取 x 最小的点
    int32_t t = 0;
    for (int32_t i = 1; i < num; i++) {
        if (interPts[i].y < interPts[t].y || (interPts[i].y == interPts[t].y && interPts[i].x < interPts[t].x)) {
            t = i;
        }
    }
    const auto& s = interPts[t]; // 起始点

    // Step 2: 所有点减去起始点，便于下一步按极角排序
    for (int32_t i = 0; i < num; i++) {
        orderedPts[i] = interPts[i] - s;
    }
    std::swap(orderedPts[0], orderedPts[t]);

    // Step 3: 按叉积（等价于按极角）对剩余点排序
    std::sort(orderedPts.begin() + 1, orderedPts.begin() + num, [](const Point2f& a, const Point2f& b) -> bool {
        const float temp = Cross2d(a, b);
        if (std::fabs(temp) < 1e-6F) {
            return VecDot(a) < VecDot(b);
        }
        return temp > 0;
    });

    // Step 4: 保证栈中至少有两个互不重合的点
    int32_t k = 1;
    for (; k < num; k++) {
        if (VecDot(orderedPts[k]) > 1e-8F) {
            break;
        }
    }
    if (k == num) {
        // 凸包退化为一个点
        orderedPts[0] = interPts[t];
        return 1;
    }
    orderedPts[1] = orderedPts[k];

    // Step 5: 扫描构建凸包，出现非凸关系时弹栈
    int32_t m = 2;
    constexpr int32_t kPreviousIndex = 2;
    for (int32_t i = k + 1; i < num; i++) {
        while (m > 1 && TriangleArea(orderedPts[i], orderedPts[m - 1], orderedPts[m - kPreviousIndex]) >= 0) {
            m--;
        }
        orderedPts[m++] = orderedPts[i];
    }
    return m;
}

float RotatedRectIou(const float* rectA, const float* rectB, int32_t mode, bool isAngle)
{
    // 将两个矩形的平均中心平移到原点，减小交点计算时的数值误差
    RectInfo shiftedA;
    RectInfo shiftedB;
    if (mode == 0) {
        shiftedA.SetInfo(rectA);
        shiftedB.SetInfo(rectB);
    } else {
        shiftedA.SetInfoWithXY(rectA);
        shiftedB.SetInfoWithXY(rectB);
    }

    const float shiftedCenterX = (shiftedA.cx + shiftedB.cx) * 0.5F;
    const float shiftedCenterY = (shiftedA.cy + shiftedB.cy) * 0.5F;
    shiftedA.cx -= shiftedCenterX;
    shiftedA.cy -= shiftedCenterY;
    shiftedB.cx -= shiftedCenterX;
    shiftedB.cy -= shiftedCenterY;

    std::vector<Point2f> pts1(kPointNum);
    std::vector<Point2f> pts2(kPointNum);
    Rect2Points(shiftedA, pts1, isAngle);
    Rect2Points(shiftedB, pts2, isAngle);

    // 非法矩形（面积为 0）
    if (shiftedA.size < 1e-14F || shiftedB.size < 1e-14F) {
        return 0.0F;
    }
    // 两个矩形完全重合
    if (IsSameRect(pts1, pts2)) {
        return 1.0F;
    }

    std::vector<Point2f> interPts(kTotalInterPoints);
    const int32_t num = CalculateIntersection(pts1, pts2, interPts);
    constexpr int32_t kMiniPts = 2;
    if (num <= kMiniPts) {
        return 0.0F;
    }

    // 对交点求凸包以得到有序轮廓，再按轮廓计算交集面积
    std::vector<Point2f> orderedPts(kTotalInterPoints);
    const int32_t numConvex = ConvexHullGraham(interPts, num, orderedPts);
    const float interArea = ContourArea(orderedPts, numConvex);
    const float unionArea = shiftedA.size + shiftedB.size - interArea;
    if (unionArea == 0.0F) {
        KERNEL_LOG_ERROR("[%s] union area of two rects must not be 0.", kRotatedNms);
        return 0.0F;
    }
    return interArea / unionArea;
}
} // namespace

namespace aicpu {
uint32_t RotatedNmsCpuKernel::GetInputAndCheck(CpuKernelContext& ctx)
{
    boxesTensor = ctx.Input(0);
    KERNEL_CHECK_NULLPTR(boxesTensor, KERNEL_STATUS_PARAM_INVALID, "[%s] get input boxes failed.", kRotatedNms);
    KERNEL_CHECK_NULLPTR(boxesTensor->GetData(), KERNEL_STATUS_PARAM_INVALID, "[%s] get input boxes data failed.",
                         kRotatedNms);
    scoresTensor = ctx.Input(kScoresIdx);
    KERNEL_CHECK_NULLPTR(scoresTensor, KERNEL_STATUS_PARAM_INVALID, "[%s] get input scores failed.", kRotatedNms);
    KERNEL_CHECK_NULLPTR(scoresTensor->GetData(), KERNEL_STATUS_PARAM_INVALID, "[%s] get input scores data failed.",
                         kRotatedNms);

    selectedBoxTensor = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(selectedBoxTensor, KERNEL_STATUS_PARAM_INVALID, "[%s] get output selected_detections failed.",
                         kRotatedNms);
    KERNEL_CHECK_NULLPTR(selectedBoxTensor->GetData(), KERNEL_STATUS_PARAM_INVALID,
                         "[%s] get output selected_detections data failed.", kRotatedNms);
    selectedIdxTensor = ctx.Output(kKeepIndicesIdx);
    KERNEL_CHECK_NULLPTR(selectedIdxTensor, KERNEL_STATUS_PARAM_INVALID, "[%s] get output keep_indices failed.",
                         kRotatedNms);
    KERNEL_CHECK_NULLPTR(selectedIdxTensor->GetData(), KERNEL_STATUS_PARAM_INVALID,
                         "[%s] get output keep_indices data failed.", kRotatedNms);

    AttrValue* iouThresholdAttr = ctx.GetAttr("iou_threshold");
    KERNEL_CHECK_NULLPTR(iouThresholdAttr, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr iou_threshold failed.",
                         kRotatedNms);
    iouThreshold = iouThresholdAttr->GetFloat();
    AttrValue* isAngleAttr = ctx.GetAttr("is_angle");
    if (isAngleAttr != nullptr) {
        isAngle = isAngleAttr->GetBool();
    }
    AttrValue* modeAttr = ctx.GetAttr("mode");
    if (modeAttr != nullptr) {
        mode = static_cast<int32_t>(modeAttr->GetInt());
    }
    return KERNEL_STATUS_OK;
}

void RotatedNmsCpuKernel::GetSortedIndexByScore(const Tensor* tensor,
                                                std::vector<std::pair<float, int32_t>>& scoreIndexVec)
{
    const int64_t totalNum = tensor->NumElements();
    const float* scores = static_cast<const float*>(tensor->GetData());
    for (int64_t i = 0; i < totalNum; ++i) {
        scoreIndexVec.emplace_back(scores[i], static_cast<int32_t>(i));
    }
    std::stable_sort(scoreIndexVec.begin(), scoreIndexVec.end(), SortScorePairDescend);
}

uint32_t RotatedNmsCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputs, kOutputs), "[%s] check input and output number failed.", kRotatedNms);
    KERNEL_HANDLE_ERROR(GetInputAndCheck(ctx), "[%s] get input and check failed.", kRotatedNms);

    std::vector<std::pair<float, int32_t>> scoreIndexVec;
    GetSortedIndexByScore(scoresTensor, scoreIndexVec);

    const float* boxes = static_cast<const float*>(boxesTensor->GetData());
    int32_t* indices = static_cast<int32_t*>(selectedIdxTensor->GetData());
    float* selectedBox = static_cast<float*>(selectedBoxTensor->GetData());

    int64_t keptNum = 0;
    for (size_t i = 0; i < scoreIndexVec.size(); ++i) {
        const int32_t idx = scoreIndexVec[i].second;
        bool keep = true;
        for (int64_t k = 0; k < keptNum && keep; ++k) {
            const int32_t keptIdx = indices[k];
            const float overlap = RotatedRectIou(boxes + keptIdx * kBoxInfoLen, boxes + idx * kBoxInfoLen, mode,
                                                 isAngle);
            keep = overlap <= iouThreshold;
        }
        if (!keep) {
            continue;
        }
        indices[keptNum] = idx;
        std::copy_n(boxes + idx * kBoxInfoLen, kBoxInfoLen, selectedBox + keptNum * kBoxInfoLen);
        ++keptNum;
    }

    std::vector<int64_t> selectedIdxShape = {keptNum};
    selectedIdxTensor->GetTensorShape()->SetDimSizes(selectedIdxShape);
    std::vector<int64_t> selectedBoxShape = {keptNum, kBoxInfoLen};
    selectedBoxTensor->GetTensorShape()->SetDimSizes(selectedBoxShape);
    KERNEL_LOG_DEBUG("[%s] selected num is [%ld].", kRotatedNms, keptNum);
    return KERNEL_STATUS_OK;
}

OPS_CV_REGISTER_CPU_KERNELV2(kRotatedNms, RotatedNmsCpuKernel);
} // namespace aicpu
