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
 * \file yolo_v5_detection_output_infershape.cpp
 * \brief YoloV5DetectionOutput 算子的 shape 推理实现(数据类型推理见 op_graph/)
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_IMG_INFO = 9; // 动态输入 x 第 10 张(img_info)
static constexpr int64_t IDX_BOX_OUT = 0;
static constexpr int64_t IDX_BOX_NUM = 1;
static constexpr size_t ATTR_POST_NMS_TOPN_IDX = 6; // 属性序与 def 声明一致
static constexpr size_t ATTR_OUT_BOX_DIM_IDX = 12;

static ge::graphStatus InferShapeYoloV5DetectionOutput(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeYoloV5DetectionOutput");

    const gert::Shape* imgInfoShape = context->GetInputShape(IDX_IMG_INFO);
    OP_CHECK_NULL_WITH_CONTEXT(context, imgInfoShape);
    OP_CHECK_IF(imgInfoShape->GetDimNum() != 2,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "img_info",
                                                         std::to_string(imgInfoShape->GetDimNum()).c_str(),
                                                         "img_info rank must be 2 ([batch, 4])"),
                return ge::GRAPH_FAILED);
    const int64_t batch = imgInfoShape->GetDim(0);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* postNmsTopn = attrs->GetInt(ATTR_POST_NMS_TOPN_IDX);
    const int64_t* outBoxDim = attrs->GetInt(ATTR_OUT_BOX_DIM_IDX);
    const int64_t postCap = (postNmsTopn != nullptr) ? *postNmsTopn : 512;
    const int64_t dimMode = (outBoxDim != nullptr) ? *outBoxDim : 3;
    OP_CHECK_IF(
        postCap <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "post_nms_topn", std::to_string(postCap).c_str(),
                                              "post_nms_topn must be greater than 0"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(dimMode != 2 && dimMode != 3,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "out_box_dim",
                                                      std::to_string(dimMode).c_str(), "out_box_dim must be 2 or 3"),
                return ge::GRAPH_FAILED);

    gert::Shape* boxOutShape = context->GetOutputShape(IDX_BOX_OUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, boxOutShape);
    if (dimMode == 3) {
        boxOutShape->SetDimNum(3);
        boxOutShape->SetDim(0, batch);
        boxOutShape->SetDim(1, 6);
        boxOutShape->SetDim(2, postCap);
    } else {
        boxOutShape->SetDimNum(2);
        boxOutShape->SetDim(0, batch);
        boxOutShape->SetDim(1, 6 * postCap);
    }

    gert::Shape* boxNumShape = context->GetOutputShape(IDX_BOX_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, boxNumShape);
    boxNumShape->SetDimNum(2);
    boxNumShape->SetDim(0, batch);
    boxNumShape->SetDim(1, 8);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeYoloV5DetectionOutput");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(YoloV5DetectionOutput).InferShape(InferShapeYoloV5DetectionOutput);
} // namespace ops
