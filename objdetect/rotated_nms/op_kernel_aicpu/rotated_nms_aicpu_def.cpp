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
 * \file rotated_nms_aicpu_def.cpp
 * \brief rotated_nms def
 */

#include "register/op_def_registry.h"
#include "../../../common/inc/aicpu/aicpu_op_def.h"

namespace ops {
class RotatedNMS : public OpDef {
public:
    explicit RotatedNMS(const char* name) : OpDef(name)
    {
        ApplyCvAicpuDefaultCfg(*this);
        this->Input("boxes").DataType({ge::DT_FLOAT, ge::DT_FLOAT16});
        this->Input("scores").DataType({ge::DT_FLOAT, ge::DT_FLOAT16});
        this->Input("labels").DataType({ge::DT_INT32, ge::DT_INT64});
        this->Output("selected_detections").DataType({ge::DT_FLOAT, ge::DT_FLOAT16});
        this->Output("keep_indices").DataType({ge::DT_INT32, ge::DT_INT64});
        this->Attr("iou_threshold").Float();
        this->Attr("is_angle").AttrType(OPTIONAL).Bool(true);
        // 源 opInfo 未配置 opsFlag（省略时允许 GE 尝试 Host CPU 常量折叠），
        // 公共配置默认为 CLOSE，此处显式覆盖为 OPEN 以保持折叠策略与迁移前一致。
        this->AICPU().ExtendCfgInfo(OP_INFO_OPS_FLAG.c_str(), OPEN_OPS_FLAG.c_str());
        this->AICPU().ExtendCfgInfo(OP_INFO_SUB_TYPE_OF_INFERSHAPE.c_str(), DEFAULT_SUB_TYPE_OF_INFERSHAPE_3.c_str());
    }
};

OP_ADD(RotatedNMS);
} // namespace ops
