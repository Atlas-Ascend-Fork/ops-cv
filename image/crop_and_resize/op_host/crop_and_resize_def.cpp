/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file crop_and_resize_def.cpp
 * \brief Operator definition of crop_and_resize
 *
 * 16 dtype combinations: x in {FP32, FP16, UINT8, UINT16, INT8, INT16, INT32, INT64}
 * x boxes in {FP32, FP16}; y follows boxes dtype; double stays on AiCpu.
 * box_index/crop_size=INT32。所有候选 format=ND，NHWC/NCHW 输入均由 ND 候选
 * 承接，format 由 infershape/tiling/check 按实际 desc format 分支解析。
 *
 * 构建注意：本文件注释会被构建脚本按行抓取拼接进 shell 命令，
 * 注释中勿出现注册宏名与未闭合括号（否则 CMake configure 报语法错误）。
 */

#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"
#include "graph/utils/type_utils.h"
#include "crop_and_resize_constraints.h"

#include <algorithm>
#include <string>
#include <vector>

namespace ops {

struct CropAndResizeCheckInput {
    ge::DataType xDtype = ge::DT_UNDEFINED;
    ge::DataType boxesDtype = ge::DT_UNDEFINED;
    ge::DataType boxIndexDtype = ge::DT_UNDEFINED;
    // x 实际 format（GetPrimaryFormat 归一化）：NCHW → dims=(N,C,H,W)；ND/NHWC → dims=(N,H,W,C)
    ge::Format xFormat = ge::FORMAT_ND;
    std::vector<int64_t> xDims;     // 空 = unknown rank([-2]) 或 0D，由 xUnknownRank 区分
    std::vector<int64_t> boxesDims; // 空 = unknown rank([-2]) 或 0D，由 boxesUnknownRank 区分
    bool xUnknownRank = false;
    bool boxesUnknownRank = false;
    // box_index 不携带 dims（无 shape 约束），仅保留 unknown rank 标志
    bool boxIndexUnknownRank = false;
    std::string method; // 空 = 属性缺省或读取失败，均按默认 bilinear 处理
    bool cropSizeHasValue = false;
    int64_t cropH = 0;
    int64_t cropW = 0;
};

// 动态 shape：unknown rank 或 expected rank 内存在 UNKNOWN_DIM。
// 这类输入由 AiCore 乐观认领，infershape 负责将 unknown rank 归一化为 UNKNOWN_DIM，
// tiling 在运行期按实际 shape 兜底；dtype/method/format/crop_size 等静态可判定约束仍先校验。
static bool HasDynamicShape(const CropAndResizeCheckInput& in)
{
    auto hasUnknownDim = [](const std::vector<int64_t>& dims) {
        return std::find(dims.begin(), dims.end(), ge::UNKNOWN_DIM) != dims.end();
    };
    return in.xUnknownRank || in.boxesUnknownRank || in.boxIndexUnknownRank ||
           (in.xDims.size() == static_cast<size_t>(X_DIM) && hasUnknownDim(in.xDims)) ||
           (in.boxesDims.size() == static_cast<size_t>(BOXES_DIM) && in.boxesDims[0] == ge::UNKNOWN_DIM);
}

static bool CheckCropAndResizeConstraints(const CropAndResizeCheckInput& in, std::string& rejectDetail)
{
    auto rejected = [&rejectDetail](const std::string& detail) {
        rejectDetail = detail;
        return false;
    };

    // dtype：AiCore 覆盖 op_proto 除 double 外的 x dtype；double 继续 fallback AiCpu
    if (in.xDtype != ge::DT_FLOAT && in.xDtype != ge::DT_FLOAT16 && in.xDtype != ge::DT_UINT8 &&
        in.xDtype != ge::DT_UINT16 && in.xDtype != ge::DT_INT8 && in.xDtype != ge::DT_INT16 &&
        in.xDtype != ge::DT_INT32 && in.xDtype != ge::DT_INT64) {
        return rejected("AICore dtype unsupported");
    }
    if (in.boxesDtype != ge::DT_FLOAT && in.boxesDtype != ge::DT_FLOAT16) {
        return rejected("boxes dtype not in {float32, float16}");
    }
    if (in.boxIndexDtype != ge::DT_INT32) {
        return rejected("box_index dtype must be int32");
    }

    // method 插值方式：SIMT kernel 支持 bilinear/nearest；bilinear_v2 继续 fallback AiCpu
    if (!in.method.empty() && in.method != "bilinear" && in.method != "nearest") {
        return rejected("method=" + in.method + ", only bilinear/nearest; bilinear_v2 falls back to AiCpu");
    }

    // x format 与 shape 无关，动态 shape 下仍可判定
    if (in.xFormat != ge::FORMAT_ND && in.xFormat != ge::FORMAT_NHWC && in.xFormat != ge::FORMAT_NCHW) {
        return rejected("x format must be ND/NHWC/NCHW, got " + ge::TypeUtils::FormatToSerialString(in.xFormat));
    }

    // crop_size 值与 shape 无关：仅保留语义正值检查。
    // 无值（非 const，V1 读不到）时静默跳过，由 tiling 阶段兜底。
    if (in.cropSizeHasValue) {
        if (in.cropH <= 0 || in.cropW <= 0) {
            return rejected("crop_h/crop_w must be positive, got [" + std::to_string(in.cropH) + ", " +
                            std::to_string(in.cropW) + "]");
        }
    }

    // 动态 shape 乐观认领：静态可判定约束已通过，具体 shape 由 tiling 在运行期兜底
    if (HasDynamicShape(in)) {
        return true;
    }

    // x shape: 仅保留 4D 结构约束
    if (in.xDims.size() != static_cast<size_t>(X_DIM)) {
        return rejected("x must be 4D (N,H,W,C)");
    }

    // boxes shape: 2D (num_boxes, 4)
    if (in.boxesDims.size() != static_cast<size_t>(BOXES_DIM)) {
        return rejected("boxes must be 2D (num_boxes, 4)");
    }
    int64_t boxCoords = in.boxesDims[1];
    if (boxCoords != ge::UNKNOWN_DIM && boxCoords != BOX_COORDS) {
        return rejected("boxes.shape[1] must be " + std::to_string(BOX_COORDS));
    }
    return true;
}

// ge::TensorDesc 侧 unknown rank 判定；Ops::Base::IsUnknownRank 仅收 gert::Shape，
// ge::Operator 上下文无 gert 类型，仓内同场景惯例为 GetDims 与 UNKNOWN_RANK 比对
static bool IsUnknownRank(const ge::TensorDesc& desc) { return desc.GetShape().GetDims() == ge::UNKNOWN_RANK; }

static ge::graphStatus CheckIfAICoreSupported(const ge::Operator& op, ge::AscendString& result)
{
    CropAndResizeCheckInput in;
    // GetInputDescByName 按值返回 TensorDesc，各取一次复用
    ge::TensorDesc xDesc = op.GetInputDescByName("x");
    ge::TensorDesc boxesDesc = op.GetInputDescByName("boxes");
    ge::TensorDesc boxIndexDesc = op.GetInputDescByName("box_index");
    in.xDtype = xDesc.GetDataType();
    in.boxesDtype = boxesDesc.GetDataType();
    in.boxIndexDtype = boxIndexDesc.GetDataType();
    // x format：V1 TensorDesc::GetFormat 直接返回 ge::Format，GetPrimaryFormat 剥离 sub-format 位
    in.xFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(xDesc.GetFormat()));
    in.xUnknownRank = IsUnknownRank(xDesc);
    in.boxesUnknownRank = IsUnknownRank(boxesDesc);
    in.boxIndexUnknownRank = IsUnknownRank(boxIndexDesc);
    std::vector<int64_t> xDims = xDesc.GetShape().GetDims();
    std::vector<int64_t> boxesDims = boxesDesc.GetShape().GetDims();
    // unknown rank([-2]) 归一化：dims 清空（见结构体注释）
    in.xDims = in.xUnknownRank ? std::vector<int64_t>{} : std::move(xDims);
    in.boxesDims = in.boxesUnknownRank ? std::vector<int64_t>{} : std::move(boxesDims);
    (void)op.GetAttr("method", in.method);
    // crop_size 值（V1 独有能力：const 时经 GetInputConstData 读前驱 Constant 节点 weights）
    ge::Tensor cropTensor;
    if (op.GetInputConstData("crop_size", cropTensor) == ge::GRAPH_SUCCESS && cropTensor.GetData() != nullptr &&
        cropTensor.GetSize() == CROP_SIZE_LEN * sizeof(int32_t)) {
        const int32_t* cropData = reinterpret_cast<const int32_t*>(cropTensor.GetData());
        in.cropSizeHasValue = true;
        in.cropH = cropData[0];
        in.cropW = cropData[1];
    }

    std::string rejectDetail;
    if (!CheckCropAndResizeConstraints(in, rejectDetail)) {
        // reason 带性能路由语义，提示该拒绝为路由行为而非错误。
        // 动态 shape 已在 CheckCropAndResizeConstraints 中乐观放行；走到这里的拒绝项
        // 均为静态可判定约束（dtype/method/format/crop_size 或结构约束）。
        // dynamicCompileStatic=True：拒绝后 FE 继续轮询 AiCpu。
        std::string json = "{\"isSupported\": \"False\", \"dynamicCompileStatic\": \"True\", \"reason\": "
                           "\"AiCore path of CropAndResize on ascend950 does not support this input (" +
                           rejectDetail + "), performance/compatibility is better on AiCpu, fallback expected.\"}";
        result = ge::AscendString(json.c_str());
        return ge::GRAPH_FAILED;
    }
    result = ge::AscendString(
        "{\"isSupported\": \"True\", \"dynamicCompileStatic\": \"True\", \"reason\": \"AICore CheckSupport Passed.\"}");
    return ge::GRAPH_SUCCESS;
}

class CropAndResize : public OpDef {
public:
    explicit CropAndResize(const char* name) : OpDef(name)
    {
        // 输入 x: 4D (N, H, W, C) ND/NHWC 或 (N, C, H, W) NCHW；NCHW 由 ND 候选承接（format
        // 由下游 infershape/tiling/check 按实际 desc format 分支解析，避免 FE 动态 shape 候选推导插转置）
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_UINT8, ge::DT_UINT8,
                       ge::DT_UINT16, ge::DT_UINT16, ge::DT_INT8, ge::DT_INT8, ge::DT_INT16, ge::DT_INT16, ge::DT_INT32,
                       ge::DT_INT32, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND})
            .AutoContiguous();

        // 输入 boxes: 2D (num_boxes, 4), float16/float32
        // 非有限 boxes 处理已移至 kernel 运行时，tiling 不再读取 boxes 值，无需 ValueDepend
        this->Input("boxes")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16,
                       ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16,
                       ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND})
            .AutoContiguous();

        // 输入 box_index: 1D (num_boxes,), int32
        this->Input("box_index")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                       ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                       ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND})
            .AutoContiguous();

        // 输入 crop_size: 1D (2,), int32
        // ValueDepend(OPTIONAL): infershape/tiling 需读取 crop_size 值
        this->Input("crop_size")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                       ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                       ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND})
            .ValueDepend(OPTIONAL)
            .AutoContiguous();

        // 输出 y: (num_boxes, crop_h, crop_w, C) ND/NHWC 或 (num_boxes, C, crop_h, crop_w) NCHW
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16,
                       ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16,
                       ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                 ge::FORMAT_ND})
            .AutoContiguous();

        // 属性: extrapolation_value (Float, 默认 0)
        this->Attr("extrapolation_value").AttrType(OPTIONAL).Float(0);

        // 属性: method (String, 默认 "bilinear", 支持 bilinear/nearest；bilinear_v2 走 AiCpu)
        this->Attr("method").AttrType(OPTIONAL).String("bilinear");

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            // true: 引擎分配阶段回调 CheckIfAICoreSupported，违反约束时拒绝并
            // fallback 到 AiCpu
            .NeedCheckSupportFlag(true)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "crop_and_resize_apt");
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfig);
        this->AICore().SetCheckSupport(CheckIfAICoreSupported);
    }
};

OP_ADD(CropAndResize);
} // namespace ops
