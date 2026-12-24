/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "grid_sampler2_d_grad_aicpu.h" // IWYU pragma: associated

#include "cpu_kernel_utils.h"
#include "iostream"
#include "utils/eigen_tensor.h"

namespace {
const char* const kGridSampler2DGrad = "GridSampler2DGrad";
const uint32_t kInputNum = 3;
const uint32_t kOutputNum = 2;
#define GRAIN_SIZE (2 * 1024)
#define NEWMEM                                                \
    int64_t* siz1 = new (std::nothrow) int64_t[INPUT_NUM4];   \
    int64_t* strid1 = new (std::nothrow) int64_t[INPUT_NUM4]; \
    int64_t* siz2 = new (std::nothrow) int64_t[INPUT_NUM4];   \
    int64_t* strid2 = new (std::nothrow) int64_t[INPUT_NUM4]; \
    int64_t* siz3 = new (std::nothrow) int64_t[INPUT_NUM4];   \
    int64_t* strid3 = new (std::nothrow) int64_t[INPUT_NUM4]; \
    int64_t* siz4 = new (std::nothrow) int64_t[INPUT_NUM4];   \
    int64_t* strid4 = new (std::nothrow) int64_t[INPUT_NUM4]; \
    int64_t* siz5 = new (std::nothrow) int64_t[INPUT_NUM4];   \
    int64_t* strid5 = new (std::nothrow) int64_t[INPUT_NUM4];
#define IFNULLPTR(ptr)                        \
    if (ptr == nullptr) {                     \
        KERNEL_LOG_ERROR("New memory fail."); \
        return KERNEL_STATUS_PARAM_INVALID;   \
    }
#define BATCHIFNULLPTR \
    IFNULLPTR(siz1)    \
    IFNULLPTR(strid1)  \
    IFNULLPTR(siz2)    \
    IFNULLPTR(strid2)  \
    IFNULLPTR(siz3)    \
    IFNULLPTR(strid3)  \
    IFNULLPTR(siz4)    \
    IFNULLPTR(strid4)  \
    IFNULLPTR(siz5)    \
    IFNULLPTR(strid5)
#define DELMEM       \
    delete[] siz1;   \
    delete[] strid1; \
    delete[] siz2;   \
    delete[] strid2; \
    delete[] siz3;   \
    delete[] strid3; \
    delete[] siz4;   \
    delete[] strid4; \
    delete[] siz5;   \
    delete[] strid5;
} // namespace

namespace aicpu {
uint32_t GridSampler2DGradCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum),
                        "GridSampler2DGrad check input and output number failed.");
    Tensor* grad_data = ctx.Input(0);
    Tensor* x_data = ctx.Input(1);
    Tensor* grid_data = ctx.Input(2);
    DataType grad_type = grad_data->GetDataType();
    DataType x_type = x_data->GetDataType();
    DataType grid_type = grid_data->GetDataType();
    if (grad_type != x_type || x_type != grid_type) {
        KERNEL_LOG_ERROR("Input[0], input[1] and input[2] must have same dtype, but get [%s], "
                         "[%s] and [%s].",
                         DTypeStr(grad_type).c_str(), DTypeStr(x_type).c_str(), DTypeStr(grid_type).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    uint32_t ret;
    switch (x_type) {
        case (DT_FLOAT16):
            ret = GridSampler2DGradComputeHalf(ctx);
            if (ret != KERNEL_STATUS_OK) {
                KERNEL_LOG_ERROR("GridSampler2DGrad kernel compute failed.");
                return ret;
            }
            break;
        case (DT_FLOAT):
            ret = GridSampler2DGradCompute<float>(ctx);
            if (ret != KERNEL_STATUS_OK) {
                KERNEL_LOG_ERROR("GridSampler2DGrad kernel compute failed.");
                return ret;
            }
            break;
        case (DT_DOUBLE):
            ret = GridSampler2DGradCompute<double>(ctx);
            if (ret != KERNEL_STATUS_OK) {
                KERNEL_LOG_ERROR("GridSampler2DGrad kernel compute failed.");
                return ret;
            }
            break;
        default:
            KERNEL_LOG_ERROR("Input data type[%s] not supported.", DTypeStr(x_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
};

inline uint32_t GetAttrValue(const aicpu::CpuKernelContext& ctx, GridInterp& interp, GridPadding& padding,
                             bool& align_corners)
{
    auto* attr1 = ctx.GetAttr("interpolation_mode");
    std::string interpolation_mode;
    interpolation_mode = (attr1 == nullptr) ? "bilinear" : attr1->GetString();
    if (interpolation_mode != "bilinear" && interpolation_mode != "nearest") {
        KERNEL_LOG_ERROR("The value of interpolation_mode must be bilinear or nearest, but get "
                         "[%s].",
                         interpolation_mode.c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (interpolation_mode == "bilinear")
        interp = GridInterp::Bilinear;
    else
        interp = GridInterp::Nearest;
    auto* attr2 = ctx.GetAttr("padding_mode");
    std::string padding_mode;
    padding_mode = (attr2 == nullptr) ? "zeros" : attr2->GetString();
    if (padding_mode != "zeros" && padding_mode != "border" && padding_mode != "reflection") {
        KERNEL_LOG_ERROR("The value of padding_mode must be one of border, reflection and "
                         "zeros, but get [%s].",
                         padding_mode.c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (padding_mode == "zeros")
        padding = GridPadding::Zeros;
    else if (padding_mode == "border")
        padding = GridPadding::Border;
    else
        padding = GridPadding::Reflection;
    auto* attr3 = ctx.GetAttr("align_corners");
    align_corners = (attr3 == nullptr) ? false : attr3->GetBool();
    return KERNEL_STATUS_OK;
}

template <typename T, GridInterp interp, GridPadding padding, bool align_corners>
void HandleCase(CpuKernelContext& ctx, int64_t N, TensorAcc<T, INPUT_NUM4>& gInp_acc,
                TensorAcc<T, INPUT_NUM4>& gGrid_acc, TensorAcc<T, INPUT_NUM4>& gOut_acc,
                TensorAcc<T, INPUT_NUM4>& inp_acc, TensorAcc<T, INPUT_NUM4>& grid_acc)
{
    ApplyGridSample<T, INPUT_NUM2, interp, padding, align_corners> grid_sample(inp_acc);
    uint32_t data_num = N;
    auto d_sizes = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    int64_t data_size = d_sizes[INPUT_NUM0] * d_sizes[INPUT_NUM1] * d_sizes[INPUT_NUM2] * d_sizes[INPUT_NUM3];
    if (data_size < GRAIN_SIZE) {
        for (size_t n = 0; n < data_num; ++n) {
            auto gInp_slice = gInp_acc[n];
            auto gGrid_slice = gGrid_acc[n];
            auto gOut_slice = gOut_acc[n];
            auto inp_slice = inp_acc[n];
            grid_sample_2d_grid_slice_iterator(grid_acc[n], [&](const Vecbit<T>& grid_x, const Vecbit<T>& grid_y,
                                                                int64_t spatial_offset, int64_t len) {
                grid_sample.backward(gInp_slice, gGrid_slice, gOut_slice, inp_slice, spatial_offset, grid_x, grid_y,
                                     len);
            });
        }
    } else {
        uint32_t min_core_num = 1;
        uint32_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - 2);
        if (max_core_num > data_num) {
            max_core_num = data_num;
        }
        if (max_core_num == 0) {
            max_core_num = 1;
        }
        auto shard_compute = [&](size_t start, size_t end) {
            for (size_t n = start; n < end; ++n) {
                auto gInp_slice = gInp_acc[n];
                auto gGrid_slice = gGrid_acc[n];
                auto gOut_slice = gOut_acc[n];
                auto inp_slice = inp_acc[n];
                grid_sample_2d_grid_slice_iterator(grid_acc[n], [&](const Vecbit<T>& grid_x, const Vecbit<T>& grid_y,
                                                                    int64_t spatial_offset, int64_t len) {
                    grid_sample.backward(gInp_slice, gGrid_slice, gOut_slice, inp_slice, spatial_offset, grid_x, grid_y,
                                         len);
                });
            }
        };
        CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, shard_compute);
    }
}

template <typename T, bool align_corners>
inline void bininear_call_true(CpuKernelContext& ctx, int64_t N, TensorAcc<T, INPUT_NUM4>& gInp_acc,
                               TensorAcc<T, INPUT_NUM4>& gGrid_acc, TensorAcc<T, INPUT_NUM4>& gOut_acc,
                               TensorAcc<T, INPUT_NUM4>& inp_acc, TensorAcc<T, INPUT_NUM4>& grid_acc,
                               GridPadding padding)
{
    switch (static_cast<GridPadding>(padding)) {
        case GridPadding::Zeros:
            HandleCase<T, GridInterp::Bilinear, GridPadding::Zeros, true>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                          inp_acc, grid_acc);
            break;
        case GridPadding::Border:
            HandleCase<T, GridInterp::Bilinear, GridPadding::Border, true>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                           inp_acc, grid_acc);
            break;
        case GridPadding::Reflection:
            HandleCase<T, GridInterp::Bilinear, GridPadding::Reflection, true>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                               inp_acc, grid_acc);
            break;
        default:
            KERNEL_LOG_ERROR("padding error.");
            break;
    }
}

template <typename T, bool align_corners>
inline void nearest_call_true(CpuKernelContext& ctx, int64_t N, TensorAcc<T, INPUT_NUM4>& gInp_acc,
                              TensorAcc<T, INPUT_NUM4>& gGrid_acc, TensorAcc<T, INPUT_NUM4>& gOut_acc,
                              TensorAcc<T, INPUT_NUM4>& inp_acc, TensorAcc<T, INPUT_NUM4>& grid_acc,
                              GridPadding padding)
{
    switch (static_cast<GridPadding>(padding)) {
        case GridPadding::Zeros:
            HandleCase<T, GridInterp::Nearest, GridPadding::Zeros, true>(ctx, N, gInp_acc, gGrid_acc, gOut_acc, inp_acc,
                                                                         grid_acc);
            break;
        case GridPadding::Border:
            HandleCase<T, GridInterp::Nearest, GridPadding::Border, true>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                          inp_acc, grid_acc);
            break;
        case GridPadding::Reflection:
            HandleCase<T, GridInterp::Nearest, GridPadding::Reflection, true>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                              inp_acc, grid_acc);
            break;
        default:
            KERNEL_LOG_ERROR("padding error.");
            break;
    }
}

template <typename T, bool align_corners>
inline void bininear_call_false(CpuKernelContext& ctx, int64_t N, TensorAcc<T, INPUT_NUM4>& gInp_acc,
                                TensorAcc<T, INPUT_NUM4>& gGrid_acc, TensorAcc<T, INPUT_NUM4>& gOut_acc,
                                TensorAcc<T, INPUT_NUM4>& inp_acc, TensorAcc<T, INPUT_NUM4>& grid_acc,
                                GridPadding padding)
{
    switch (static_cast<GridPadding>(padding)) {
        case GridPadding::Zeros:
            HandleCase<T, GridInterp::Bilinear, GridPadding::Zeros, false>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                           inp_acc, grid_acc);
            break;
        case GridPadding::Border:
            HandleCase<T, GridInterp::Bilinear, GridPadding::Border, false>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                            inp_acc, grid_acc);
            break;
        case GridPadding::Reflection:
            HandleCase<T, GridInterp::Bilinear, GridPadding::Reflection, false>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                                inp_acc, grid_acc);
            break;
        default:
            KERNEL_LOG_ERROR("padding error.");
            break;
    }
}

template <typename T, bool align_corners>
inline void nearest_call_false(CpuKernelContext& ctx, int64_t N, TensorAcc<T, INPUT_NUM4>& gInp_acc,
                               TensorAcc<T, INPUT_NUM4>& gGrid_acc, TensorAcc<T, INPUT_NUM4>& gOut_acc,
                               TensorAcc<T, INPUT_NUM4>& inp_acc, TensorAcc<T, INPUT_NUM4>& grid_acc,
                               GridPadding padding)
{
    switch (static_cast<GridPadding>(padding)) {
        case GridPadding::Zeros:
            HandleCase<T, GridInterp::Nearest, GridPadding::Zeros, false>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                          inp_acc, grid_acc);
            break;
        case GridPadding::Border:
            HandleCase<T, GridInterp::Nearest, GridPadding::Border, false>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                           inp_acc, grid_acc);
            break;
        case GridPadding::Reflection:
            HandleCase<T, GridInterp::Nearest, GridPadding::Reflection, false>(ctx, N, gInp_acc, gGrid_acc, gOut_acc,
                                                                               inp_acc, grid_acc);
            break;
        default:
            KERNEL_LOG_ERROR("padding error.");
            break;
    }
}

template <typename T>
uint32_t GridSampler2DGradCpuKernel::GridSampler2DGradCompute(CpuKernelContext& ctx)
{
    Tensor* grad_data = ctx.Input(0);
    auto grad_shape = grad_data->GetTensorShape();
    auto grad_dims = grad_shape->GetDimSizes();
    Tensor* x_data = ctx.Input(1);
    auto x_shape = x_data->GetTensorShape();
    auto x_dims = x_shape->GetDimSizes();
    Tensor* grid_data = ctx.Input(2);
    auto grid_shape = grid_data->GetTensorShape();
    auto grid_dims = grid_shape->GetDimSizes();
    if (grad_dims[0] != x_dims[0] || grid_dims[0] != x_dims[0] || grid_dims[INPUT_NUM3] != INPUT_NUM2) {
        KERNEL_LOG_ERROR("The shape of grid [%ld, %ld, %ld, %ld] is invalid.", grid_dims[0], grid_dims[1],
                         grid_dims[INPUT_NUM2], grid_dims[INPUT_NUM2]);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    Tensor* dx_data = ctx.Output(0);
    T* dx_data_addr = static_cast<T*>(dx_data->GetData());
    auto dx_shape = dx_data->GetTensorShape();
    auto dx_dims = dx_shape->GetDimSizes();
    int64_t dx_data_num = dx_data->NumElements();
    for (int64_t i = 0; i < dx_data_num; i++) {
        dx_data_addr[i] = static_cast<T>(0);
    }
    Tensor* dgrid_data = ctx.Output(1);
    auto dgrid_shape = dgrid_data->GetTensorShape();
    auto dgrid_dims = dgrid_shape->GetDimSizes();
    GridInterp interp;
    GridPadding padding;
    bool align_corners;
    KERNEL_HANDLE_ERROR(GetAttrValue(ctx, interp, padding, align_corners), "[%s] check attrs failed.",
                        kGridSampler2DGrad)
    Tensor* input = x_data;
    Tensor* grad_output_ = grad_data;
    Tensor* grid = grid_data;
    Tensor* grad_input = dx_data;
    Tensor* grad_grid = dgrid_data;
    auto input_shape = x_data->GetTensorShape();
    auto input_dims = input_shape->GetDimSizes();
    auto N = input_dims[0];
    NEWMEM
    BATCHIFNULLPTR
    auto gInp_acc = accessor<T, 4>(grad_input, siz1, strid1);
    auto gGrid_acc = accessor<T, 4>(grad_grid, siz2, strid2);
    auto gOut_acc = accessor<T, 4>(grad_output_, siz3, strid3);
    auto inp_acc = accessor<T, 4>(input, siz4, strid4);
    auto grid_acc = accessor<T, 4>(grid, siz5, strid5);
    if (align_corners) {
        switch (static_cast<GridInterp>(interp)) {
            case GridInterp::Bilinear:
                bininear_call_true<T, true>(ctx, N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc, padding);
                break;
            case GridInterp::Nearest:
                nearest_call_true<T, true>(ctx, N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc, padding);
        }
    } else {
        switch (static_cast<GridInterp>(interp)) {
            case GridInterp::Bilinear:
                bininear_call_false<T, false>(ctx, N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc, padding);
                break;
            case GridInterp::Nearest:
                nearest_call_false<T, false>(ctx, N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc, padding);
        }
    }
    DELMEM
    return KERNEL_STATUS_OK;
}

uint32_t GridSampler2DGradCpuKernel::GridSampler2DGradComputeHalf(CpuKernelContext& ctx)
{
    Tensor* grad_data = ctx.Input(0);
    auto grad_shape = grad_data->GetTensorShape();
    auto grad_dims = grad_shape->GetDimSizes();
    Tensor* x_data = ctx.Input(1);
    auto x_shape = x_data->GetTensorShape();
    auto x_dims = x_shape->GetDimSizes();
    Tensor* grid_data = ctx.Input(2);
    auto grid_shape = grid_data->GetTensorShape();
    auto grid_dims = grid_shape->GetDimSizes();
    if (grad_dims[0] != x_dims[0] || grid_dims[0] != x_dims[0] || grid_dims[INPUT_NUM3] != INPUT_NUM2) {
        KERNEL_LOG_ERROR("The shape of grid [%ld, %ld, %ld, %ld] is invalid.", grid_dims[0], grid_dims[1],
                         grid_dims[INPUT_NUM2], grid_dims[INPUT_NUM3]);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    Tensor* dx_data = ctx.Output(0);
    float* dx_data_addr = static_cast<float*>(dx_data->GetData());
    auto dx_shape = dx_data->GetTensorShape();
    auto dx_dims = dx_shape->GetDimSizes();
    int64_t dx_data_num = dx_data->NumElements();
    for (int64_t i = 0; i < dx_data_num; i++) {
        dx_data_addr[i] = static_cast<float>(0);
    }
    Tensor* dgrid_data = ctx.Output(1);
    auto dgrid_shape = dgrid_data->GetTensorShape();
    auto dgrid_dims = dgrid_shape->GetDimSizes();
    GridInterp interp;
    GridPadding padding;
    bool align_corners;
    KERNEL_HANDLE_ERROR(GetAttrValue(ctx, interp, padding, align_corners), "[%s] check attrs failed.",
                        kGridSampler2DGrad)
    Tensor* input = x_data;
    Tensor* grad_output_ = grad_data;
    Tensor* grid = grid_data;
    Tensor* grad_input = dx_data;
    Tensor* grad_grid = dgrid_data;
    auto input_shape = x_data->GetTensorShape();
    auto input_dims = input_shape->GetDimSizes();
    auto N = input_dims[0];

    NEWMEM
    BATCHIFNULLPTR
    auto gInp_acc = accessor<float, 4>(grad_input, siz1, strid1);
    auto gGrid_acc = accessor<float, 4>(grad_grid, siz2, strid2);
    auto gOut_acc = accessor<float, 4>(grad_output_, siz3, strid3);
    auto inp_acc = accessor<float, 4>(input, siz4, strid4);
    auto grid_acc = accessor<float, 4>(grid, siz5, strid5);
    if (align_corners) {
        switch (static_cast<GridInterp>(interp)) {
            case GridInterp::Bilinear:
                bininear_call_true<float, true>(ctx, N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc, padding);
                break;
            case GridInterp::Nearest:
                nearest_call_true<float, true>(ctx, N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc, padding);
        }
    } else {
        switch (static_cast<GridInterp>(interp)) {
            case GridInterp::Bilinear:
                bininear_call_false<float, false>(ctx, N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc, padding);
                break;
            case GridInterp::Nearest:
                nearest_call_false<float, false>(ctx, N, gInp_acc, gGrid_acc, gOut_acc, inp_acc, grid_acc, padding);
        }
    }
    DELMEM
    return KERNEL_STATUS_OK;
}
REGISTER_CPU_KERNEL(kGridSampler2DGrad, GridSampler2DGradCpuKernel);
} // namespace aicpu
