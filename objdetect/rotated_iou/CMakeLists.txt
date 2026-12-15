# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ascend950 / DAV_3510 only.
set(SUPPORT_COMPUTE_UNIT "DAV_3510")
set(SUPPORT_TILING_DIR "arch35")

set(_ROTATED_IOU_SOC_SUPPORTED FALSE)
foreach(_ROTATED_IOU_UNIT IN LISTS ASCEND_COMPUTE_UNIT)
    get_npu_arch_by_soc_version("${_ROTATED_IOU_UNIT}" _ROTATED_IOU_UNIT_ARCH)
    if(NOT _ROTATED_IOU_UNIT_ARCH)
        set(_ROTATED_IOU_UNIT_ARCH "${_ROTATED_IOU_UNIT}")
    endif()
    string(TOUPPER "${_ROTATED_IOU_UNIT_ARCH}" _ROTATED_IOU_UNIT_ARCH)
    if(_ROTATED_IOU_UNIT_ARCH IN_LIST SUPPORT_COMPUTE_UNIT)
        set(_ROTATED_IOU_SOC_SUPPORTED TRUE)
        break()
    endif()
endforeach()

if(NOT _ROTATED_IOU_SOC_SUPPORTED)
    message(STATUS "rotated_iou: none of (${SUPPORT_COMPUTE_UNIT}) is in target SoCs (${ASCEND_COMPUTE_UNIT}); skip operator.")
    get_filename_component(OP_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
    if(NEED_COMPILE_OPS AND (NOT OP_NAME IN_LIST NEED_COMPILE_OPS))
        return()
    endif()
    if(OP_NAME IN_LIST COMPILED_OPS)
        return()
    endif()
    set(COMPILED_OPS
        ${COMPILED_OPS} ${OP_NAME}
        CACHE STRING "Compiled Ops" FORCE)
    set(COMPILED_OP_DIRS
        ${COMPILED_OP_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}
        CACHE STRING "Compiled Ops Dirs" FORCE)
    add_opbase_modules()
    return()
endif()
unset(_ROTATED_IOU_SOC_SUPPORTED)
unset(_ROTATED_IOU_UNIT)
unset(_ROTATED_IOU_UNIT_ARCH)

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(NOT ENABLE_TEST AND NOT BENCHMARK)
    list(REMOVE_ITEM CURRENT_DIRS tests)
endif()
foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()

require_pypto_pro(rotated_iou)
set(_ROTATED_IOU_SAVED_CU ${ASCEND_COMPUTE_UNIT})
set(ASCEND_COMPUTE_UNIT "ascend950")
enable_pypto_kernel(rotated_iou)
set(ASCEND_COMPUTE_UNIT ${_ROTATED_IOU_SAVED_CU})
unset(_ROTATED_IOU_SAVED_CU)
add_all_modules_sources(OPTYPE rotated_iou ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})
