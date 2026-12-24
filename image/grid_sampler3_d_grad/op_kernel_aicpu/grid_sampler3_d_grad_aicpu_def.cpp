/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>

#include "register/op_def_registry.h"
#include "../../../common/inc/aicpu/aicpu_op_def.h"

namespace ops {
namespace {
class GridSampler3DGrad : public OpDef {
public:
    explicit GridSampler3DGrad(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> dtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_DOUBLE};
        ApplyCvAicpuDefaultCfg(*this);
        this->Input("grad").ParamType(REQUIRED).DataType(dtypes);
        this->Input("x").ParamType(REQUIRED).DataType(dtypes);
        this->Input("grid").ParamType(REQUIRED).DataType(dtypes);
        this->Output("dx").ParamType(REQUIRED).DataType(dtypes);
        this->Output("dgrid").ParamType(REQUIRED).DataType(dtypes);
        this->Attr("interpolation_mode").AttrType(OPTIONAL).String("bilinear");
        this->Attr("padding_mode").AttrType(OPTIONAL).String("zeros");
        this->Attr("align_corners").AttrType(OPTIONAL).Bool(false);
    }
};
} // namespace

OP_ADD(GridSampler3DGrad);
} // namespace ops
