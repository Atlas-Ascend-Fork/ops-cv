# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(SUPPORT_COMPUTE_UNIT "DAV_3510" "DAV_9201" "DAV_9202")
set(SUPPORT_TILING_DIR "arch35" "arch35" "arch35")

# ascend310n 与 ascend960pr 同属 DAV_9202，但本算子未注册 ascend310n。
string(TOUPPER "${ASCEND_COMPUTE_UNIT}" _targets)
list(REMOVE_ITEM _targets ASCEND310N)
set(_tiling_soc "")
foreach(_target IN LISTS _targets)
    get_npu_arch_by_soc_version("${_target}" _arch)
    string(TOUPPER "${_arch}" _arch)
    if(_target IN_LIST SUPPORT_COMPUTE_UNIT OR _arch IN_LIST SUPPORT_COMPUTE_UNIT)
        string(TOLOWER "${_target}" _tiling_soc)
        break()
    endif()
endforeach()

if(NOT _tiling_soc)
    # 非支持平台仅登记算子，供 --ops 校验。
    add_all_modules_sources(OPTYPE sync_resize_bilinear_v2_grad ACLNNTYPE aclnn_exclude)
    return()
endif()

require_pypto_pro(sync_resize_bilinear_v2_grad)
# 仅生成共用的 tiling 头文件时固定使用 ascend950。
set(_saved_soc "${ASCEND_COMPUTE_UNIT}")
set(ASCEND_COMPUTE_UNIT "ascend950")
enable_pypto_kernel(sync_resize_bilinear_v2_grad)
set(ASCEND_COMPUTE_UNIT "${_saved_soc}")
add_ops_compile_options(SyncResizeBilinearV2Grad OPTIONS --cce-auto-sync=off)

if(ENABLE_TEST OR BENCHMARK)
    add_subdirectory(tests)
endif()

# 公共接口只匹配单个 SoC；多 SoC 构建按首个支持的目标注册共用的 arch35。
set(ASCEND_COMPUTE_UNIT "${_tiling_soc}")
add_all_modules_sources(OPTYPE sync_resize_bilinear_v2_grad ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})
set(ASCEND_COMPUTE_UNIT "${_saved_soc}")
