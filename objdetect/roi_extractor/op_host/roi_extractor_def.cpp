/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"

namespace ops {

class RoiExtractor : public OpDef {
public:
    explicit RoiExtractor(const char* name) : OpDef(name)
    {
        // DYNAMIC_INPUT：FPN 各层（L=1~4，各层 dtype/C 一致、H/W 逐层不同，ND + 逻辑 NCHW 4 维）
        this->Input("features")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            // 格式标签 ND：GE 图边界原生接受（零 transdata），kernel 直调链路字节布局不变
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("rois")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .ValueDepend(OPTIONAL);
        // index：融合配套 OPTIONAL_INPUT，kernel 按 legacy 非 310P 行为忽略
        this->Input("index")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // 8 属性（与 GE REG_OP 默认值一致，nn_detect_ops.h:2005-2012）
        this->Attr("finest_scale").AttrType(OPTIONAL).Int(56);
        this->Attr("roi_scale_factor").AttrType(OPTIONAL).Float(0.0f);
        this->Attr("spatial_scale").AttrType(OPTIONAL).ListFloat({0.25f, 0.125f, 0.0625f, 0.03125f});
        this->Attr("pooled_height").AttrType(OPTIONAL).Int(7);
        this->Attr("pooled_width").AttrType(OPTIONAL).Int(7);
        this->Attr("sample_num").AttrType(OPTIONAL).Int(0);
        this->Attr("pool_mode").AttrType(OPTIONAL).String("avg");
        this->Attr("aligned").AttrType(OPTIONAL).Bool(true);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "roi_extractor_apt");

        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicore_config);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicore_config);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicore_config);
    }
};

OP_ADD(RoiExtractor);
} // namespace ops
