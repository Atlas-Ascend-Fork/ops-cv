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
 * \file yolo_v5_detection_output_def.cpp
 * \brief YoloV5DetectionOutput 算子定义（PyPTO-Pro kernel）
 */

#include "op_common/op_host/util/op_arch_helper.h"
#include "register/op_def_registry.h"

namespace ops {
class YoloV5DetectionOutput : public OpDef {
public:
    explicit YoloV5DetectionOutput(const char* name) : OpDef(name)
    {
        // 动态输入 x: N=3K+1 张量, kernel 按 K=3 实现, host 校验 N==10
        this->Input("x")
            .ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("box_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("box_out_num")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        // 14 个属性与 REG_OP(YoloV5DetectionOutput) 属性表逐一对应（顺序一致）
        this->Attr("biases").AttrType(REQUIRED).ListFloat();
        this->Attr("boxes").AttrType(OPTIONAL).Int(3);
        this->Attr("coords").AttrType(OPTIONAL).Int(4);
        this->Attr("classes").AttrType(OPTIONAL).Int(80);
        this->Attr("relative").AttrType(OPTIONAL).Bool(true);
        this->Attr("obj_threshold").AttrType(OPTIONAL).Float(0.5);
        this->Attr("post_nms_topn").AttrType(OPTIONAL).Int(512);
        this->Attr("score_threshold").AttrType(OPTIONAL).Float(0.5);
        this->Attr("iou_threshold").AttrType(OPTIONAL).Float(0.45f);
        this->Attr("pre_nms_topn").AttrType(OPTIONAL).Int(512);
        this->Attr("N").AttrType(OPTIONAL).Int(10);
        this->Attr("resize_origin_img_to_net").AttrType(OPTIONAL).Bool(false);
        this->Attr("out_box_dim").AttrType(OPTIONAL).Int(3);
        this->Attr("alpha").AttrType(OPTIONAL).Float(2.0);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "yolo_v5_detection_output")
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false");
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_3510, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9201, aicoreConfig);
        opbase::ArchConfigHelper::AddConfigByArch(this->AICore(), Ops::Base::DAV_9202, aicoreConfig);
    }
};
OP_ADD(YoloV5DetectionOutput);
} // namespace ops
