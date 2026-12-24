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
 * \file resize_grad_aicpu_def.cpp
 * \brief resize_grad def
 */

#include "register/op_def_registry.h"
#include "../../../common/inc/aicpu/aicpu_op_def.h"

namespace ops {
/*
此配置项针对动态shape的场景，配置AI CPU的infershape方式，有以下几种取值：
1：根据inputshape可直接推导outputshape。
2：部分计算的infershape，根据tensorData的值做简单的计算。
3：全部计算的infershape，但最大shape可预估，按照算子最大的shape申请内存。
4：无法由inputshape推导出算子的输出shape，也无法推导出输出range，此种情况需要在算子实现时进行内存的申请，计算完成后，返回output和输出shape。
默认值为1。
*/
class ResizeGrad : public OpDef {
public:
    explicit ResizeGrad(const char* name) : OpDef(name)
    {
        ApplyCvAicpuDefaultCfg(*this);
        // 输入/输出 dtype 与 canndev 源 aicpu_kernel.ini 保持一致。
        this->Input("grads").DataType({ge::DT_INT64, ge::DT_INT32, ge::DT_INT16, ge::DT_UINT32, ge::DT_UINT16,
                                       ge::DT_UINT8, ge::DT_UINT64, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_DOUBLE});
        this->Input("roi").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_DOUBLE});
        this->Input("scales").ParamType(OPTIONAL).DataType({ge::DT_FLOAT});
        this->Input("original_size").DataType({ge::DT_INT64, ge::DT_INT32});
        this->Output("y").DataType({ge::DT_INT64, ge::DT_INT32, ge::DT_INT16, ge::DT_UINT32, ge::DT_UINT16,
                                    ge::DT_UINT8, ge::DT_UINT64, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_DOUBLE});
        this->Attr("coordinate_transformation_mode").AttrType(OPTIONAL).String("half_pixel");
        this->Attr("cubic_coeff_a").AttrType(OPTIONAL).Float(-0.75);
        this->Attr("exclude_outside").AttrType(OPTIONAL).Int(0);
        this->Attr("extrapolation_value").AttrType(OPTIONAL).Float(0.0);
        this->Attr("mode").AttrType(OPTIONAL).String("nearest");
        this->Attr("nearest_mode").AttrType(OPTIONAL).String("round_prefer_floor");
        this->Attr("data_format").AttrType(OPTIONAL).String("NCHW");
        // canndev 源 aicpu_kernel.ini 中 opInfo.opsFlag=OPS_FLAG_OPEN，跟随源侧配置。
        this->AICPU().ExtendCfgInfo(OP_INFO_OPS_FLAG.c_str(), OPEN_OPS_FLAG.c_str());
    }
};

OP_ADD(ResizeGrad);
} // namespace ops
