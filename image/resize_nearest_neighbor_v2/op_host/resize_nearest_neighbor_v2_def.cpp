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
 * \file resize_nearest_neighbor_v2.cpp
 * \brief resize_nearest_neighbor_v2
 */
#include "op_common/op_host/util/op_arch_helper.h"
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> valueDataType = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
                                                        ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};

static const std::vector<ge::DataType> sizeDataType = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                                                       ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};

static const std::vector<ge::Format> resizeNearestNeighborV2Format = {
    ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC,
};

static const std::vector<ge::Format> sizeFormat = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                   ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

static const std::vector<ge::DataType> valueDataType5162 = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};

static const std::vector<ge::DataType> sizeDataType5162 = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};

static const std::vector<ge::Format> resizeNearestNeighborV2Format5162 = {ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                                                                          ge::FORMAT_NCHW};

static const std::vector<ge::Format> sizeFormat5162 = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

class ResizeNearestNeighborV2 : public OpDef {
public:
    explicit ResizeNearestNeighborV2(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(valueDataType)
            .Format(resizeNearestNeighborV2Format)
            .UnknownShapeFormat(resizeNearestNeighborV2Format);
        this->Input("size")
            .ParamType(REQUIRED)
            .ValueDepend(OPTIONAL)
            .DataType(sizeDataType)
            .Format(sizeFormat)
            .UnknownShapeFormat(sizeFormat);
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(valueDataType)
            .Format(resizeNearestNeighborV2Format)
            .UnknownShapeFormat(resizeNearestNeighborV2Format);

        this->Attr("align_corners").AttrType(OPTIONAL).Bool(false);
        this->Attr("half_pixel_centers").AttrType(OPTIONAL).Bool(false);
        this->Attr("scales").AttrType(OPTIONAL).ListFloat({0.0f, 0.0f});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "resize_nearest_neighbor_v2_apt");
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfig);
        this->AICore().AddConfig("mc62", aicoreConfig);

        OpAICoreConfig aicoreConfig5162;
        aicoreConfig5162.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "resize_nearest_neighbor_v2_apt");
        aicoreConfig5162.Input("x")
            .ParamType(REQUIRED)
            .DataType(valueDataType5162)
            .Format(resizeNearestNeighborV2Format5162)
            .UnknownShapeFormat(resizeNearestNeighborV2Format5162);
        aicoreConfig5162.Input("size")
            .ParamType(REQUIRED)
            .ValueDepend(OPTIONAL)
            .DataType(sizeDataType5162)
            .Format(sizeFormat5162)
            .UnknownShapeFormat(sizeFormat5162);
        aicoreConfig5162.Output("y")
            .ParamType(REQUIRED)
            .DataType(valueDataType5162)
            .Format(resizeNearestNeighborV2Format5162)
            .UnknownShapeFormat(resizeNearestNeighborV2Format5162);
        this->AICore().AddConfig("ascend5162", aicoreConfig5162);
    }
};

OP_ADD(ResizeNearestNeighborV2);
} // namespace ops
