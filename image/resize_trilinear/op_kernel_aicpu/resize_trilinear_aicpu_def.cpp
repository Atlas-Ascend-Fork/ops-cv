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
 * \file resize_trilinear_aicpu_def.cpp
 * \brief ResizeTrilinear def
 */

#include "register/op_def_registry.h"
#include "../../../common/inc/aicpu/aicpu_op_def.h"

namespace ops {
class ResizeTrilinear : public OpDef {
public:
    explicit ResizeTrilinear(const char* name) : OpDef(name)
    {
        ApplyCvAicpuDefaultCfg(*this);
        this->Input("x").DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_DOUBLE});
        this->Input("size").DataType({ge::DT_INT32});
        this->Output("y").DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_DOUBLE});
        this->Attr("align_corners").AttrType(OPTIONAL).Bool(false);
        this->Attr("half_pixel_centers").AttrType(OPTIONAL).Bool(false);
        // 源仓信息库未配置 opsFlag（有效值为 OPEN，允许 GE 尝试 Host CPU 常量折叠），
        // 公共配置默认为 CLOSE，此处显式覆盖为 OPEN 以保持折叠策略与迁移前一致。
        this->AICPU().ExtendCfgInfo(OP_INFO_OPS_FLAG.c_str(), OPEN_OPS_FLAG.c_str());
    }
};

OP_ADD(ResizeTrilinear);
} // namespace ops
