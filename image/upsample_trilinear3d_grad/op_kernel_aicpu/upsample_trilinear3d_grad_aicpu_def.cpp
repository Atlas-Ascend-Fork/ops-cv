/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file upsample_trilinear3d_grad_aicpu_def.cpp
 * \brief UpsampleTrilinear3dGrad def
 */

#include "register/op_def_registry.h"
#include "../../../common/inc/aicpu/aicpu_op_def.h"

namespace ops {
class UpsampleTrilinear3dGrad : public OpDef {
public:
    explicit UpsampleTrilinear3dGrad(const char* name) : OpDef(name)
    {
        ApplyCvAicpuDefaultCfg(*this);
        this->Input("grad_output").DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_DOUBLE});
        this->Output("y").DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_DOUBLE});
        this->Attr("input_size").AttrType(REQUIRED).ListInt({});
        this->Attr("output_size").AttrType(OPTIONAL).ListInt({});
        this->Attr("scales").AttrType(OPTIONAL).ListFloat({});
        this->Attr("align_corners").AttrType(OPTIONAL).Bool(false);
    }
};

OP_ADD(UpsampleTrilinear3dGrad);
} // namespace ops
