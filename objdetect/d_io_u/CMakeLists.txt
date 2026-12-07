# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(SUPPORT_COMPUTE_UNIT "DAV_3510" "DAV_9201" "DAV_9202")
set(SUPPORT_TILING_DIR "arch35" "arch35" "arch35")

# 构建芯片按 npuArch 与 SUPPORT_COMPUTE_UNIT 匹配（同 arch 的 SoC 共享条目，
# 如 ascend950/ascend350 同属 DAV_3510）；无 npuArch 映射的芯片回退小写 soc 名比较。
set(_DIOU_SOC_SUPPORTED FALSE)
foreach(_DIOU_UNIT IN LISTS ASCEND_COMPUTE_UNIT)
    get_npu_arch_by_soc_version("${_DIOU_UNIT}" _DIOU_UNIT_ARCH)
    if(NOT _DIOU_UNIT_ARCH)
        set(_DIOU_UNIT_ARCH "${_DIOU_UNIT}")
    endif()
    string(TOUPPER "${_DIOU_UNIT_ARCH}" _DIOU_UNIT_ARCH)
    if(_DIOU_UNIT_ARCH IN_LIST SUPPORT_COMPUTE_UNIT)
        set(_DIOU_SOC_SUPPORTED TRUE)
        break()
    endif()
endforeach()
unset(_DIOU_UNIT)
unset(_DIOU_UNIT_ARCH)
if(NOT _DIOU_SOC_SUPPORTED)
    unset(_DIOU_SOC_SUPPORTED)
    message(STATUS "d_io_u: none of (${SUPPORT_COMPUTE_UNIT}) is in target SoCs (${ASCEND_COMPUTE_UNIT}); skip operator.")

    get_filename_component(OP_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
    if(NEED_COMPILE_OPS AND (NOT OP_NAME IN_LIST NEED_COMPILE_OPS))
        return()
    endif()
    if(OP_NAME IN_LIST COMPILED_OPS)
        return()
    endif()
    set(COMPILED_OPS
        ${COMPILED_OPS} ${OP_NAME}
        CACHE STRING "Compiled Ops" FORCE
      )
    set(COMPILED_OP_DIRS
        ${COMPILED_OP_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}
        CACHE STRING "Compiled Ops Dirs" FORCE
      )
    add_opbase_modules()
    return()
endif()

# PyPTO 算子接入（与 yolo_v5_detection_output 相同）：
#   1) require_pypto_pro：环境中没有 pypto_pro 时告警并跳过本算子
#   2) enable_pypto_kernel：configure 阶段对 op_kernel/d_io_u.py 做 codegen，生成 tiling/tilingkey 头文件。
#      生成的头文件只描述 tiling 结构和 tiling key，与目标芯片无关，因此固定按 ascend950 生成。
require_pypto_pro(d_io_u)
set(_DIOU_SAVED_COMPUTE_UNIT ${ASCEND_COMPUTE_UNIT})
set(ASCEND_COMPUTE_UNIT "ascend950")
enable_pypto_kernel(d_io_u)
set(ASCEND_COMPUTE_UNIT ${_DIOU_SAVED_COMPUTE_UNIT})
unset(_DIOU_SAVED_COMPUTE_UNIT)

if(ENABLE_TEST OR BENCHMARK)
    add_subdirectory(tests)
endif()

add_all_modules_sources(OPTYPE d_io_u ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
                        TILING_DIR ${SUPPORT_TILING_DIR})
