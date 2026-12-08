/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file resize_bilinear_v2_grad_def.cpp
 * \brief resize_bilinear_v2_grad_def
 */
#include "op_common/op_host/util/op_arch_helper.h"
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> gradsDataType = {ge::DT_BF16,  ge::DT_FLOAT16, ge::DT_FLOAT,   ge::DT_FLOAT,
                                                        ge::DT_FLOAT, ge::DT_BF16,    ge::DT_FLOAT16, ge::DT_FLOAT,
                                                        ge::DT_FLOAT, ge::DT_FLOAT};

static const std::vector<ge::DataType> yDataType = {ge::DT_BF16,    ge::DT_FLOAT16, ge::DT_BF16,    ge::DT_FLOAT16,
                                                    ge::DT_FLOAT,   ge::DT_BF16,    ge::DT_FLOAT16, ge::DT_BF16,
                                                    ge::DT_FLOAT16, ge::DT_FLOAT};

static const std::vector<ge::Format> format = {ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                                               ge::FORMAT_NCHW, ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC,
                                               ge::FORMAT_NHWC, ge::FORMAT_NHWC};

class ResizeBilinearV2Grad : public OpDef {
public:
    explicit ResizeBilinearV2Grad(const char* name) : OpDef(name)
    {
        this->Input("grads").ParamType(REQUIRED).DataType(gradsDataType).Format(format);
        this->Input("original_image").ParamType(REQUIRED).DataType(yDataType).Format(format);
        this->Output("y").ParamType(REQUIRED).DataType(yDataType).Format(format);

        this->Attr("align_corners").AttrType(OPTIONAL).Bool(false);
        this->Attr("half_pixel_centers").AttrType(OPTIONAL).Bool(false);
        this->Attr("scales").AttrType(OPTIONAL).ListFloat({0.0f, 0.0f});
        this->Attr("input_size").AttrType(OPTIONAL).ListInt({-1});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "resize_bilinear_v2_grad_apt");
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfig);
    }
};

OP_ADD(ResizeBilinearV2Grad);
} // namespace ops
