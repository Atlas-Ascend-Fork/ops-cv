# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 四个平台共用 host tiling；设备架构选择仍由公共 PyPTO 构建负责。
set(SYNC_RESIZE_BILINEAR_V2_GRAD_COMPUTE_UNIT ascend350 ascend950 ascend960dt ascend960pr)

if(ASCEND_COMPUTE_UNIT IN_LIST SYNC_RESIZE_BILINEAR_V2_GRAD_COMPUTE_UNIT)
    # 缺少 PyPTO 时连同 tests 跳过；codegen 必须先于 tiling 源文件注册。
    require_pypto_pro(sync_resize_bilinear_v2_grad)
    enable_pypto_kernel(sync_resize_bilinear_v2_grad)

    if(ENABLE_TEST OR BENCHMARK)
        add_subdirectory(tests)
    endif()
endif()

# 非支持平台也需登记算子，通过 --ops 校验；host tiling 按 COMPUTE_UNIT 裁剪。
# add_all_modules_sources 会自动把 PYPTO_GEN_DIR 加入 tiling 的 include 路径。
add_all_modules_sources(OPTYPE sync_resize_bilinear_v2_grad ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ${SYNC_RESIZE_BILINEAR_V2_GRAD_COMPUTE_UNIT}
                        TILING_DIR arch35 arch35 arch35 arch35)
