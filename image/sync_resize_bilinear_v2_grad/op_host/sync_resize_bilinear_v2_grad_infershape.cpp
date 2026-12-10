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
 * \file sync_resize_bilinear_v2_grad_infershape.cpp
 * \brief SyncResizeBilinearV2Grad算子的shape推理实现
 */

#include <string>

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "infershape_utils.h"

using namespace ge;
namespace ops {

static constexpr size_t GRADS_IDX = 0;
static constexpr size_t ORIGINAL_IMAGE_IDX = 1;
static constexpr size_t Y_IDX = 0;
static constexpr size_t DIM_LEN_4D = 4;
static constexpr size_t N_DIM_IDX = 0;
static constexpr size_t C_DIM_IDX_NCHW = 1;
static constexpr size_t C_DIM_IDX_NHWC = 3;
static constexpr size_t H_DIM_IDX_NCHW = 2;
static constexpr size_t W_DIM_IDX_NCHW = 3;
static constexpr size_t H_DIM_IDX_NHWC = 1;
static constexpr size_t W_DIM_IDX_NHWC = 2;
static constexpr size_t ATTR_INDEX_ORI_IMAGE_SIZE = 1;

static ge::graphStatus InferShape4SyncResizeBilinearV2Grad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4SyncResizeBilinearV2Grad");

    const gert::Shape* gradsShape = context->GetInputShape(GRADS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradsShape);
    const gert::Shape* originalImageShape = context->GetInputShape(ORIGINAL_IMAGE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, originalImageShape);
    gert::Shape* yShape = context->GetOutputShape(Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // format校验前置：desc的format与rank无关，unknown rank场景同样必须合法
    auto imageDesc = context->GetInputDesc(ORIGINAL_IMAGE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, imageDesc);
    ge::Format inputFormat = imageDesc->GetOriginFormat();
    OP_CHECK_IF(inputFormat != FORMAT_NCHW && inputFormat != FORMAT_NHWC,
                OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "original_image",
                                           Ops::Base::ToString(inputFormat).c_str(), "NCHW or NHWC"),
                return GRAPH_FAILED);

    // unknown rank（dimNum为UNKNOWN_DIM_NUM=-2）：动态rank场景尽力推导输出shape
    const bool gradsUnknownRank = Ops::Base::IsUnknownRank(*gradsShape);
    const bool imageUnknownRank = Ops::Base::IsUnknownRank(*originalImageShape);
    if (gradsUnknownRank || imageUnknownRank) {
        // rank已知的一侧仍必须是4D
        if (!gradsUnknownRank) {
            OP_CHECK_IF(gradsShape->GetDimNum() != DIM_LEN_4D,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "grads",
                                                                 std::to_string(gradsShape->GetDimNum()).c_str(),
                                                                 "The rank of input grads must be 4"),
                        return GRAPH_FAILED);
        }
        if (!imageUnknownRank) {
            OP_CHECK_IF(
                originalImageShape->GetDimNum() != DIM_LEN_4D,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "original_image",
                                                         std::to_string(originalImageShape->GetDimNum()).c_str(),
                                                         "The rank of input original_image must be 4"),
                return GRAPH_FAILED);
        }
        // a) original_image rank已知：y = original_image（grads unknown rank时N/C校验交由运行期tiling）
        if (!imageUnknownRank) {
            *yShape = *originalImageShape;
            OP_LOGD(context->GetNodeName(), "output y shape = %s (grads unknown rank, y = original_image)",
                    Ops::Base::ToString(*yShape).c_str());
            return ge::GRAPH_SUCCESS;
        }
        // b) original_image rank未知、grads rank已知4D：从grads取N/C、ori_image_size属性取H0/W0拼y
        if (!gradsUnknownRank) {
            auto attrs = context->GetAttrs();
            const gert::ContinuousVector* oriImageSize = nullptr;
            if (attrs != nullptr) {
                oriImageSize = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_INDEX_ORI_IMAGE_SIZE);
            }
            if (oriImageSize != nullptr && oriImageSize->GetSize() == 2) {
                const auto* oriSizeData = reinterpret_cast<const int64_t*>(oriImageSize->GetData());
                const int64_t lenSrcH = oriSizeData[0];
                const int64_t lenSrcW = oriSizeData[1];
                yShape->SetDimNum(DIM_LEN_4D);
                if (inputFormat == FORMAT_NHWC) {
                    yShape->SetDim(N_DIM_IDX, gradsShape->GetDim(N_DIM_IDX));
                    yShape->SetDim(H_DIM_IDX_NHWC, lenSrcH);
                    yShape->SetDim(W_DIM_IDX_NHWC, lenSrcW);
                    yShape->SetDim(C_DIM_IDX_NHWC, gradsShape->GetDim(C_DIM_IDX_NHWC));
                } else {
                    yShape->SetDim(N_DIM_IDX, gradsShape->GetDim(N_DIM_IDX));
                    yShape->SetDim(C_DIM_IDX_NCHW, gradsShape->GetDim(C_DIM_IDX_NCHW));
                    yShape->SetDim(H_DIM_IDX_NCHW, lenSrcH);
                    yShape->SetDim(W_DIM_IDX_NCHW, lenSrcW);
                }
                OP_LOGD(context->GetNodeName(),
                        "output y shape = %s (original_image unknown rank, "
                        "N/C from grads and H0/W0 from attr ori_image_size)",
                        Ops::Base::ToString(*yShape).c_str());
                return ge::GRAPH_SUCCESS;
            }
        }
        // c) 双输入rank未知或ori_image_size属性缺失/非法：输出unknown rank，交由执行期tiling兜底
        OP_LOGD(context->GetNodeName(), "inputs are unknown rank (or attr ori_image_size unavailable), "
                                        "set output as unknown rank.");
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(gradsShape->GetDimNum() != DIM_LEN_4D || originalImageShape->GetDimNum() != DIM_LEN_4D,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "grads and original_image",
                                                          (std::to_string(gradsShape->GetDimNum()) + " and " +
                                                           std::to_string(originalImageShape->GetDimNum()))
                                                              .c_str(),
                                                          "The rank of input grads and original_image must be 4"),
                return GRAPH_FAILED);

    const size_t cIdx = inputFormat == FORMAT_NHWC ? C_DIM_IDX_NHWC : C_DIM_IDX_NCHW;
    // 动态shape：N/C一致性校验容忍unknown dim(-1)，任一方为-1时跳过该维比较
    const int64_t gradsDimN = gradsShape->GetDim(N_DIM_IDX);
    const int64_t imageDimN = originalImageShape->GetDim(N_DIM_IDX);
    OP_CHECK_IF(gradsDimN != ge::UNKNOWN_DIM && imageDimN != ge::UNKNOWN_DIM && gradsDimN != imageDimN,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "grads and original_image",
                    (std::to_string(gradsDimN) + " and " + std::to_string(imageDimN)).c_str(),
                    "The N dim of input grads and original_image must be the same"),
                return GRAPH_FAILED);
    const int64_t gradsDimC = gradsShape->GetDim(cIdx);
    const int64_t imageDimC = originalImageShape->GetDim(cIdx);
    OP_CHECK_IF(gradsDimC != ge::UNKNOWN_DIM && imageDimC != ge::UNKNOWN_DIM && gradsDimC != imageDimC,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "grads and original_image",
                    (std::to_string(gradsDimC) + " and " + std::to_string(imageDimC)).c_str(),
                    "The C dim of input grads and original_image must be the same"),
                return GRAPH_FAILED);

    *yShape = *originalImageShape;
    OP_LOGD(context->GetNodeName(), "output y shape = %s", Ops::Base::ToString(*yShape).c_str());
    OP_LOGD(context->GetNodeName(), "Do InferShape4SyncResizeBilinearV2Grad success");

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SyncResizeBilinearV2Grad).InferShape(InferShape4SyncResizeBilinearV2Grad);
} // namespace ops
