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
 * \file roi_pooling_with_arg_max_aicpu_def.cpp
 * \brief roi_pooling_with_arg_max def
 */

#include "register/op_def_registry.h"
#include "../../../common/inc/aicpu/aicpu_op_def.h"

namespace ops {
class RoiPoolingWithArgMax : public OpDef {
public:
    explicit RoiPoolingWithArgMax(const char* name) : OpDef(name)
    {
        ApplyCvAicpuDefaultCfg(*this);
        this->Input("x").DataType({ge::DT_FLOAT, ge::DT_FLOAT16});
        this->Input("rois").DataType({ge::DT_FLOAT, ge::DT_FLOAT16});
        this->Input("roi_actual_num").ParamType(OPTIONAL).DataType({ge::DT_INT32, ge::DT_INT32});
        this->Output("y").DataType({ge::DT_FLOAT, ge::DT_FLOAT16});
        this->Output("argmax").DataType({ge::DT_INT32, ge::DT_INT32});
        this->Attr("pooled_h").AttrType(REQUIRED).Int();
        this->Attr("pooled_w").AttrType(REQUIRED).Int();
        this->Attr("spatial_scale_h").AttrType(REQUIRED).Float();
        this->Attr("spatial_scale_w").AttrType(REQUIRED).Float();
        this->Attr("pool_channel").AttrType(REQUIRED).Int();
        // 源 opInfo 未配置 opsFlag（省略时允许 GE 尝试 Host CPU 常量折叠），
        // 公共配置默认为 CLOSE，此处显式覆盖为 OPEN 以保持折叠策略与迁移前一致。
        this->AICPU().ExtendCfgInfo(OP_INFO_OPS_FLAG.c_str(), OPEN_OPS_FLAG.c_str());
    }
};

OP_ADD(RoiPoolingWithArgMax);
} // namespace ops
