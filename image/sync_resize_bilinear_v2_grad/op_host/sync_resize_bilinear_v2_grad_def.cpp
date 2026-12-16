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
 * \file sync_resize_bilinear_v2_grad_def.cpp
 * \brief SyncResizeBilinearV2Grad算子的定义
 */
#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {
static const std::vector<ge::DataType> g_gradsDataType = {ge::DT_FLOAT, ge::DT_FLOAT};

static const std::vector<ge::DataType> g_imageDataType = {ge::DT_FLOAT, ge::DT_FLOAT};

static const std::vector<ge::Format> g_format = {ge::FORMAT_NCHW, ge::FORMAT_NHWC};

class SyncResizeBilinearV2Grad : public OpDef {
public:
    explicit SyncResizeBilinearV2Grad(const char* name) : OpDef(name)
    {
        this->Input("grads").ParamType(REQUIRED).DataType(g_gradsDataType).Format(g_format);
        this->Input("original_image").ParamType(REQUIRED).DataType(g_imageDataType).Format(g_format);
        this->Output("y").ParamType(REQUIRED).DataType(g_imageDataType).Format(g_format);

        this->Attr("size").AttrType(OPTIONAL).ListInt({});
        this->Attr("ori_image_size").AttrType(OPTIONAL).ListInt({});
        this->Attr("src_start_w").AttrType(OPTIONAL).Int(0);
        this->Attr("dst_start_w").AttrType(OPTIONAL).Int(0);
        this->Attr("align_corners").AttrType(OPTIONAL).Bool(false);
        this->Attr("half_pixel_centers").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false");
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfig);
    }
};

OP_ADD(SyncResizeBilinearV2Grad);
} // namespace ops
