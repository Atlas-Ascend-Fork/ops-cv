# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# yolo_pre_detection 由 CANNBot DSL（op_dsl/yolo_pre_detection.py）实现，只有 AOT Native 导出线：
# Host 侧为 opkit 生成的 Native 归档（Prepare/registry），设备侧为 9 个 kernel 变体，
# 没有 op_host/op_api/op_kernel 的 C++ 源码，也没有 aclnn 接口。
# add_all_modules_sources 发现 op_dsl/<op>.py 后调用 enable_cannbotdsl_kernel 接入 DSL 编译链路，
# 该链路仅在 ASCEND_COMPUTE_UNIT 含 CANNBOTDSL_COMPUTE_UNIT（默认 ascend950）时激活。
add_all_modules_sources(OPTYPE yolo_pre_detection ACLNNTYPE aclnn_exclude)
