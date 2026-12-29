# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# NOTE: Portions of this code were AI-generated and have been
# technically reviewed for functional accuracy and security

# ascend950 / DAV_3510 only.
set(SUPPORT_COMPUTE_UNIT "DAV_3510")
set(SUPPORT_TILING_DIR "arch35")

set(_BLEND_FACE_BG_SOC_SUPPORTED FALSE)
foreach(_BLEND_FACE_BG_UNIT IN LISTS ASCEND_COMPUTE_UNIT)
    get_npu_arch_by_soc_version("${_BLEND_FACE_BG_UNIT}" _BLEND_FACE_BG_UNIT_ARCH)
    if(NOT _BLEND_FACE_BG_UNIT_ARCH)
        set(_BLEND_FACE_BG_UNIT_ARCH "${_BLEND_FACE_BG_UNIT}")
    endif()
    string(TOUPPER "${_BLEND_FACE_BG_UNIT_ARCH}" _BLEND_FACE_BG_UNIT_ARCH)
    if(_BLEND_FACE_BG_UNIT_ARCH IN_LIST SUPPORT_COMPUTE_UNIT)
        set(_BLEND_FACE_BG_SOC_SUPPORTED TRUE)
        break()
    endif()
endforeach()

if(NOT _BLEND_FACE_BG_SOC_SUPPORTED)
    message(STATUS "blend_face_bg_part_one: none of (${SUPPORT_COMPUTE_UNIT}) is in target SoCs (${ASCEND_COMPUTE_UNIT}); skip operator.")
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
unset(_BLEND_FACE_BG_SOC_SUPPORTED)
unset(_BLEND_FACE_BG_UNIT)
unset(_BLEND_FACE_BG_UNIT_ARCH)

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)

if(NOT ENABLE_TEST AND NOT BENCHMARK)
    list(REMOVE_ITEM CURRENT_DIRS tests)
endif()

foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()

# PyPTO-Pro kernel integration (configure-time codegen of op_kernel/blend_face_bg_part_one.py).
# Both calls must run before add_all_modules_sources so the tiling target picks up PYPTO_GEN_DIR.
require_pypto_pro(blend_face_bg_part_one)
set(_BLEND_FACE_BG_SAVED_CU ${ASCEND_COMPUTE_UNIT})
set(ASCEND_COMPUTE_UNIT "ascend950")
enable_pypto_kernel(blend_face_bg_part_one)
set(ASCEND_COMPUTE_UNIT ${_BLEND_FACE_BG_SAVED_CU})
unset(_BLEND_FACE_BG_SAVED_CU)

add_all_modules_sources(OPTYPE blend_face_bg_part_one ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})
