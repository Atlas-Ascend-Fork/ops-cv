/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UPSAMPLE_BICUBIC2D_AA_GRAD_ERROR_H
#define UPSAMPLE_BICUBIC2D_AA_GRAD_ERROR_H

#include <string>
#include "log/log.h"
#include "op_api/error_report_util.h"

namespace optiling {
// 参数缺失/非法（用户可闭环）统一走 EZ0037，日志携带参数约束指引
inline void ReportBicubicGradMissingArgument(const char* opName, const char* paramName, const char* reason)
{
    error_report::ReportInvalidArgument(opName, paramName, reason);
}

// tiling 阶段内部状态类失败（框架对象为空/平台信息异常/tiling 资源检查）走 OP_LOGE 自带的
// EZ9999 内部错误码上报，不占用用户错误码段（EZ1008 注册项缺 Possible Cause/Symptom，
// 用户无法闭环）；与 roi_align_rotated 及 ops-nn PR!19279 同类整改口径一致。
inline void ReportBicubicGradTilingError(const char* opName, const std::string& reason)
{
    OP_LOGE(opName,
            "%s. Please check that the CANN package, driver and operator binary match the device; if the issue "
            "persists, collect the operator logs and contact technical support.",
            reason.c_str());
}
} // namespace optiling
#endif
