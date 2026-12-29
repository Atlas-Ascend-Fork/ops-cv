/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "voxelization_aicpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#include "aicpu/cv_aicpu_register.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* const kVoxelization = "Voxelization";

// 输入槽位：0 为 points，其余槽位按语义命名
constexpr int64_t kVoxelSizeIdx = 1;
constexpr int64_t kCoorsRangeIdx = 2;
// 输出槽位：0 为 voxels，其余槽位按语义命名
constexpr int64_t kCoorsIdx = 1;
constexpr int64_t kNumPointsPerVoxelIdx = 2;
constexpr int64_t kVoxelNumIdx = 3;

constexpr uint32_t kInputs = 3;
constexpr uint32_t kOutputs = 4;
constexpr int64_t kSpatialDim = 3;   // 体素坐标维度，coors_range 为 [xmin, ymin, zmin, xmax, ymax, zmax]
constexpr int64_t kGridSizeZIdx = 2; // 体素坐标按 (z, y, x) 存放
constexpr size_t kPointsRank = 2;
constexpr int32_t kInvalidCoor = -1;
constexpr int32_t kUnlimited = -1;

// 体素坐标 (z, y, x) 在一维 coor_to_voxelidx 中的下标
int64_t VoxelIndex(const int32_t* coor, int64_t coorOffset, const std::vector<int32_t>& gridSize)
{
    return static_cast<int64_t>(coor[coorOffset]) * gridSize[0] * gridSize[1] +
           static_cast<int64_t>(coor[coorOffset + 1]) * gridSize[0] + coor[coorOffset + kGridSizeZIdx];
}
} // namespace

namespace aicpu {
uint32_t VoxelizationCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputs, kOutputs), "[%s] check input and output number failed.",
                        kVoxelization);
    KERNEL_HANDLE_ERROR(CheckParam(ctx), "[%s] check params failed.", kVoxelization);

    const DataType dataType = ctx.Input(0)->GetDataType();
    uint32_t ret = KERNEL_STATUS_OK;
    switch (dataType) {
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
            KERNEL_LOG_ERROR("[%s] input points dtype [%s] is not supported.", kVoxelization,
                             DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("[%s] kernel compute failed with data type [%s].", kVoxelization, DTypeStr(dataType).c_str());
    }
    return ret;
}

uint32_t VoxelizationCpuKernel::CheckParam(CpuKernelContext& ctx)
{
    Tensor* points = ctx.Input(0);
    KERNEL_CHECK_NULLPTR(points->GetData(), KERNEL_STATUS_PARAM_INVALID, "[%s] get input points data failed.",
                         kVoxelization);
    Tensor* voxelSize = ctx.Input(kVoxelSizeIdx);
    KERNEL_CHECK_NULLPTR(voxelSize->GetData(), KERNEL_STATUS_PARAM_INVALID, "[%s] get input voxel_size data failed.",
                         kVoxelization);
    Tensor* coorsRange = ctx.Input(kCoorsRangeIdx);
    KERNEL_CHECK_NULLPTR(coorsRange->GetData(), KERNEL_STATUS_PARAM_INVALID, "[%s] get input coors_range data failed.",
                         kVoxelization);
    Tensor* voxels = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(voxels->GetData(), KERNEL_STATUS_PARAM_INVALID, "[%s] get output voxels data failed.",
                         kVoxelization);
    Tensor* coors = ctx.Output(kCoorsIdx);
    KERNEL_CHECK_NULLPTR(coors->GetData(), KERNEL_STATUS_PARAM_INVALID, "[%s] get output coors data failed.",
                         kVoxelization);
    Tensor* numPointsPerVoxel = ctx.Output(kNumPointsPerVoxelIdx);
    KERNEL_CHECK_NULLPTR(numPointsPerVoxel->GetData(), KERNEL_STATUS_PARAM_INVALID,
                         "[%s] get output num_points_per_voxel data failed.", kVoxelization);
    Tensor* voxelNum = ctx.Output(kVoxelNumIdx);
    KERNEL_CHECK_NULLPTR(voxelNum->GetData(), KERNEL_STATUS_PARAM_INVALID, "[%s] get output voxel_num data failed.",
                         kVoxelization);

    AttrValue* attrMaxPoints = ctx.GetAttr("max_points");
    KERNEL_CHECK_NULLPTR(attrMaxPoints, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr max_points failed.", kVoxelization);
    AttrValue* attrMaxVoxels = ctx.GetAttr("max_voxels");
    KERNEL_CHECK_NULLPTR(attrMaxVoxels, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr max_voxels failed.", kVoxelization);
    AttrValue* attrDeterministic = ctx.GetAttr("deterministic");
    KERNEL_CHECK_NULLPTR(attrDeterministic, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr deterministic failed.",
                         kVoxelization);

    KERNEL_CHECK_FALSE(points->GetTensorShape()->GetDimSizes().size() == kPointsRank, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] input points rank must be 2, but got [%zu].", kVoxelization,
                       points->GetTensorShape()->GetDimSizes().size());
    const DataType pointsType = points->GetDataType();
    KERNEL_CHECK_FALSE(pointsType == voxelSize->GetDataType(), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] dtype of input voxel_size [%s] must be same with input points [%s].", kVoxelization,
                       DTypeStr(voxelSize->GetDataType()).c_str(), DTypeStr(pointsType).c_str());
    KERNEL_CHECK_FALSE(pointsType == coorsRange->GetDataType(), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] dtype of input coors_range [%s] must be same with input points [%s].", kVoxelization,
                       DTypeStr(coorsRange->GetDataType()).c_str(), DTypeStr(pointsType).c_str());

    // DoCompute 固定读取 voxel_size[0..2]、coors_range[0..5] 以及每个点的前 3 个特征
    KERNEL_CHECK_FALSE(!(voxelSize->NumElements() < static_cast<uint64_t>(kSpatialDim)), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] input voxel_size must have at least [%ld] elements, but got [%lu].", kVoxelization,
                       kSpatialDim, voxelSize->NumElements());
    KERNEL_CHECK_FALSE(!(coorsRange->NumElements() < static_cast<uint64_t>(2 * kSpatialDim)),
                       KERNEL_STATUS_PARAM_INVALID,
                       "[%s] input coors_range must have at least [%ld] elements, but got [%lu].", kVoxelization,
                       2 * kSpatialDim, coorsRange->NumElements());
    const std::vector<int64_t>& pointsDims = points->GetTensorShape()->GetDimSizes();
    const int64_t numFeatures = pointsDims[1];
    KERNEL_CHECK_FALSE(!(numFeatures < kSpatialDim), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] input points must have at least [%ld] features, but got [%ld].", kVoxelization,
                       kSpatialDim, numFeatures);

    // voxels 按 points 的数据类型写入，其余输出固定为 INT32
    KERNEL_CHECK_FALSE(!(voxels->GetDataType() != pointsType), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] dtype of output voxels [%s] must be same with input points [%s].", kVoxelization,
                       DTypeStr(voxels->GetDataType()).c_str(), DTypeStr(pointsType).c_str());
    KERNEL_CHECK_FALSE(!(coors->GetDataType() != DT_INT32 || numPointsPerVoxel->GetDataType() != DT_INT32 ||
                         voxelNum->GetDataType() != DT_INT32),
                       KERNEL_STATUS_PARAM_INVALID,
                       "[%s] dtype of output coors [%s], num_points_per_voxel [%s] and voxel_num [%s] must be INT32.",
                       kVoxelization, DTypeStr(coors->GetDataType()).c_str(),
                       DTypeStr(numPointsPerVoxel->GetDataType()).c_str(), DTypeStr(voxelNum->GetDataType()).c_str());

    // 输出最多写入 voxelCap 个体素，这些体素合计最多容纳 pointsCap 个点
    const int64_t numPoints = pointsDims[0];
    const int64_t voxelCap = (attrMaxVoxels->GetInt() == kUnlimited) ?
                                 numPoints :
                                 std::max<int64_t>(0, std::min(numPoints, attrMaxVoxels->GetInt()));
    const int64_t pointCap = (attrMaxPoints->GetInt() == kUnlimited) ? numPoints :
                                                                       std::max<int64_t>(0, attrMaxPoints->GetInt());
    int64_t pointsCap = 0;
    if (pointCap > 0) {
        pointsCap = (voxelCap > numPoints / pointCap) ? numPoints : voxelCap * pointCap;
    }
    KERNEL_CHECK_FALSE(!(coors->NumElements() < static_cast<uint64_t>(voxelCap * kSpatialDim)),
                       KERNEL_STATUS_PARAM_INVALID,
                       "[%s] output coors must have at least [%ld] elements, but got [%lu].", kVoxelization,
                       voxelCap * kSpatialDim, coors->NumElements());
    KERNEL_CHECK_FALSE(!(numPointsPerVoxel->NumElements() < static_cast<uint64_t>(voxelCap)),
                       KERNEL_STATUS_PARAM_INVALID,
                       "[%s] output num_points_per_voxel must have at least [%ld] elements, but got [%lu].",
                       kVoxelization, voxelCap, numPointsPerVoxel->NumElements());
    KERNEL_CHECK_FALSE(!(static_cast<int64_t>(voxels->NumElements()) < pointsCap * numFeatures),
                       KERNEL_STATUS_PARAM_INVALID,
                       "[%s] output voxels must have at least [%ld] elements, but got [%ld].", kVoxelization,
                       pointsCap * numFeatures, static_cast<int64_t>(voxels->NumElements()));
    KERNEL_CHECK_FALSE(!(voxelNum->NumElements() < 1), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] output voxel_num must have at least 1 element, but got [%lu].", kVoxelization,
                       voxelNum->NumElements());
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t VoxelizationCpuKernel::DoCompute(CpuKernelContext& ctx)
{
    const T* points = reinterpret_cast<const T*>(ctx.Input(0)->GetData());
    const T* voxelSize = reinterpret_cast<const T*>(ctx.Input(kVoxelSizeIdx)->GetData());
    const T* coorsRange = reinterpret_cast<const T*>(ctx.Input(kCoorsRangeIdx)->GetData());
    T* voxels = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    int32_t* coors = reinterpret_cast<int32_t*>(ctx.Output(kCoorsIdx)->GetData());
    int32_t* numPointsPerVoxel = reinterpret_cast<int32_t*>(ctx.Output(kNumPointsPerVoxelIdx)->GetData());
    int32_t* voxelNum = reinterpret_cast<int32_t*>(ctx.Output(kVoxelNumIdx)->GetData());
    *voxelNum = 0;
    // 输出缓冲区内容未定义，先整体清零再按体素累加
    std::fill_n(numPointsPerVoxel, ctx.Output(kNumPointsPerVoxelIdx)->NumElements(), 0);

    const auto maxPoints = static_cast<int32_t>(ctx.GetAttr("max_points")->GetInt());
    const auto maxVoxels = static_cast<int32_t>(ctx.GetAttr("max_voxels")->GetInt());

    const auto pointsDims = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    const int64_t numPoints = pointsDims[0];
    const int64_t numFeatures = pointsDims[1];

    std::vector<int32_t> gridSize(kSpatialDim, 0);
    int64_t voxelGridNum = 1;
    for (int64_t i = 0; i < kSpatialDim; ++i) {
        const double step = static_cast<double>(voxelSize[i]);
        const double rangeLow = static_cast<double>(coorsRange[i]);
        const double rangeHigh = static_cast<double>(coorsRange[kSpatialDim + i]);
        const double gridNum = static_cast<double>(
            std::round(static_cast<double>((coorsRange[kSpatialDim + i] - coorsRange[i]) / voxelSize[i])));
        KERNEL_CHECK_FALSE(!(!(step > 0.0)), KERNEL_STATUS_PARAM_INVALID,
                           "[%s] voxel_size [%ld] must be positive, but got [%lf].", kVoxelization, i, step);
        KERNEL_CHECK_FALSE(!(!(rangeHigh > rangeLow)), KERNEL_STATUS_PARAM_INVALID,
                           "[%s] coors_range max [%lf] must be greater than min [%lf] at dim [%ld].", kVoxelization,
                           rangeHigh, rangeLow, i);
        KERNEL_CHECK_FALSE(!(!(gridNum >= 1.0) || gridNum > static_cast<double>(INT32_MAX)),
                           KERNEL_STATUS_PARAM_INVALID,
                           "[%s] grid size of dim [%ld] must be in range [1, %d], but got [%lf].", kVoxelization, i,
                           INT32_MAX, gridNum);
        gridSize[i] = static_cast<int32_t>(gridNum);
        // coor_to_voxelidx 按 int32 下标访问，三个维度的乘积不能超过 INT32_MAX
        KERNEL_CHECK_FALSE(!(voxelGridNum > INT32_MAX / gridSize[i]), KERNEL_STATUS_PARAM_INVALID,
                           "[%s] total grid size must not exceed [%d].", kVoxelization, INT32_MAX);
        voxelGridNum *= gridSize[i];
    }

    std::unique_ptr<int32_t[]> coor(new (std::nothrow) int32_t[static_cast<size_t>(numPoints * kSpatialDim)]);
    std::unique_ptr<int32_t[]> coorToVoxelIdx(new (std::nothrow) int32_t[static_cast<size_t>(voxelGridNum)]);
    KERNEL_CHECK_NULLPTR(coor.get(), KERNEL_STATUS_PARAM_INVALID, "[%s] allocate coor failed.", kVoxelization);
    KERNEL_CHECK_NULLPTR(coorToVoxelIdx.get(), KERNEL_STATUS_PARAM_INVALID, "[%s] allocate coor_to_voxelidx failed.",
                         kVoxelization);
    std::fill_n(coor.get(), numPoints * kSpatialDim, 0);
    std::fill_n(coorToVoxelIdx.get(), voxelGridNum, kInvalidCoor);

    // 逐点计算体素坐标 (z, y, x)，超出 coors_range 的点标记为无效
    std::vector<int32_t> tmpCoor(kSpatialDim, kInvalidCoor);
    for (int64_t i = 0; i < numPoints; ++i) {
        const int64_t pointsOffset = i * numFeatures;
        const int64_t coorOffset = i * kSpatialDim;
        bool outOfRange = false;
        for (int64_t j = 0; j < kSpatialDim; ++j) {
            const T step = voxelSize[j];
            const int32_t idx = static_cast<int32_t>(
                std::floor(static_cast<double>((points[pointsOffset + j] - coorsRange[j]) / step)));
            if (idx < 0 || idx >= gridSize[j]) {
                outOfRange = true;
                break;
            }
            tmpCoor[kSpatialDim - 1 - j] = idx;
        }
        if (outOfRange) {
            std::fill_n(coor.get() + coorOffset, kSpatialDim, kInvalidCoor);
        } else {
            std::copy(tmpCoor.begin(), tmpCoor.end(), coor.get() + coorOffset);
        }
    }

    // 按点顺序分配体素编号并填充 voxels / coors / num_points_per_voxel
    for (int64_t i = 0; i < numPoints; ++i) {
        const int64_t coorOffset = i * kSpatialDim;
        if (coor[coorOffset] == kInvalidCoor) {
            continue;
        }
        int32_t voxelIdx = coorToVoxelIdx[VoxelIndex(coor.get(), coorOffset, gridSize)];
        if (voxelIdx == kInvalidCoor) {
            if (maxVoxels != kUnlimited && *voxelNum >= maxVoxels) {
                continue;
            }
            voxelIdx = *voxelNum;
            ++(*voxelNum);
            coorToVoxelIdx[VoxelIndex(coor.get(), coorOffset, gridSize)] = voxelIdx;
            std::copy_n(coor.get() + coorOffset, kSpatialDim, coors + static_cast<int64_t>(voxelIdx) * kSpatialDim);
        }

        const int32_t pointNumInVoxel = numPointsPerVoxel[voxelIdx];
        // max_points 为 -1 时不限制单个体素内的点数
        if (maxPoints != kUnlimited && pointNumInVoxel >= maxPoints) {
            continue;
        }
        const int64_t voxelsOffset = static_cast<int64_t>(voxelIdx) * maxPoints * numFeatures +
                                     static_cast<int64_t>(pointNumInVoxel) * numFeatures;
        std::copy_n(points + i * numFeatures, numFeatures, voxels + voxelsOffset);
        ++numPointsPerVoxel[voxelIdx];
    }
    return KERNEL_STATUS_OK;
}

OPS_CV_REGISTER_CPU_KERNELV2(kVoxelization, VoxelizationCpuKernel);
} // namespace aicpu
