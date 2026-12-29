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
 * \file psa_mask_grad_aicpu_def.cpp
 * \brief psa_mask_grad def
 */

#include "register/op_def_registry.h"
#include "../../../common/inc/aicpu/aicpu_op_def.h"

namespace ops {
class PSAMaskGrad : public OpDef {
public:
    explicit PSAMaskGrad(const char* name) : OpDef(name)
    {
        ApplyCvAicpuDefaultCfg(*this);
        this->Input("y_grad").DataType({ge::DT_DOUBLE, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT64, ge::DT_INT32,
                                        ge::DT_INT16, ge::DT_INT8, ge::DT_UINT64, ge::DT_UINT32, ge::DT_UINT16,
                                        ge::DT_UINT8});
        this->Output("x_grad").DataType({ge::DT_DOUBLE, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT64, ge::DT_INT32,
                                         ge::DT_INT16, ge::DT_INT8, ge::DT_UINT64, ge::DT_UINT32, ge::DT_UINT16,
                                         ge::DT_UINT8});
        this->Attr("psa_type").Int();
        this->Attr("num").Int();
        this->Attr("h_feature").Int();
        this->Attr("w_feature").Int();
        this->Attr("h_mask").Int();
        this->Attr("w_mask").Int();
        this->Attr("half_h_mask").Int();
        this->Attr("half_w_mask").Int();
    }
};

OP_ADD(PSAMaskGrad);
} // namespace ops
