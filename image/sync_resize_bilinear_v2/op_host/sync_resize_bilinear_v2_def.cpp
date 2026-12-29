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
 * \file sync_resize_bilinear_v2_def.cpp
 * \brief sync_resize_bilinear_v2_def
 */
#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {
// x/y 仅支持 FLOAT32，与图模式 REG_OP(SyncResizeBilinearV2) 定义一致
static const std::vector<ge::DataType> valueDataTypeX = {ge::DT_FLOAT, ge::DT_FLOAT};
static const std::vector<ge::DataType> valueDataTypeY = {ge::DT_FLOAT, ge::DT_FLOAT};

static const std::vector<ge::DataType> sizeDataType = {ge::DT_INT32, ge::DT_INT32};

static const std::vector<ge::Format> resizeBilinearV2Format = {ge::FORMAT_NCHW, ge::FORMAT_NHWC};

static const std::vector<ge::Format> sizeFormat = {ge::FORMAT_ND, ge::FORMAT_ND};

class SyncResizeBilinearV2 : public OpDef {
public:
    explicit SyncResizeBilinearV2(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(valueDataTypeX)
            .Format(resizeBilinearV2Format)
            .UnknownShapeFormat(resizeBilinearV2Format);
        this->Input("size")
            .ParamType(REQUIRED)
            .ValueDepend(OPTIONAL)
            .DataType(sizeDataType)
            .Format(sizeFormat)
            .UnknownShapeFormat(sizeFormat);
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(valueDataTypeY)
            .Format(resizeBilinearV2Format)
            .UnknownShapeFormat(resizeBilinearV2Format);

        // 属性序与内置旧版 REG_OP(SyncResizeBilinearV2) 逐字一致，无 dtype 属性
        this->Attr("ori_image_size").AttrType(OPTIONAL).ListInt({});
        this->Attr("split_size").AttrType(OPTIONAL).ListInt({});
        this->Attr("src_start_w").AttrType(OPTIONAL).Int(0);
        this->Attr("dst_start_w").AttrType(OPTIONAL).Int(0);
        this->Attr("align_corners").AttrType(OPTIONAL).Bool(false);
        this->Attr("half_pixel_centers").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "sync_resize_bilinear_v2_apt");
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfig);
    }
};

OP_ADD(SyncResizeBilinearV2);
} // namespace ops
