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
set(_YOLO_SOC_SUPPORTED FALSE)
foreach(_YOLO_UNIT IN LISTS ASCEND_COMPUTE_UNIT)
    get_npu_arch_by_soc_version("${_YOLO_UNIT}" _YOLO_UNIT_ARCH)
    if(NOT _YOLO_UNIT_ARCH)
        set(_YOLO_UNIT_ARCH "${_YOLO_UNIT}")
    endif()
    string(TOUPPER "${_YOLO_UNIT_ARCH}" _YOLO_UNIT_ARCH)
    if(_YOLO_UNIT_ARCH IN_LIST SUPPORT_COMPUTE_UNIT)
        set(_YOLO_SOC_SUPPORTED TRUE)
        break()
    endif()
endforeach()
unset(_YOLO_UNIT)
unset(_YOLO_UNIT_ARCH)
if(NOT _YOLO_SOC_SUPPORTED)
    unset(_YOLO_SOC_SUPPORTED)
    message(STATUS "yolo_v5_detection_output: none of (${SUPPORT_COMPUTE_UNIT}) is in target SoCs (${ASCEND_COMPUTE_UNIT}); skip operator.")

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

require_pypto_pro(yolo_v5_detection_output)

set(_YOLO_MIN_CANN_VERSION "9.3.0")
set(_YOLO_CANN_VERSION "")
if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/version.info")
    file(READ "${ASCEND_CANN_PACKAGE_PATH}/compiler/version.info" _YOLO_VERSION_INFO)
    string(REGEX MATCH "Version=([0-9]+\\.[0-9]+\\.[0-9]+)" _YOLO_VERSION_MATCH "${_YOLO_VERSION_INFO}")
    if(_YOLO_VERSION_MATCH)
        set(_YOLO_CANN_VERSION "${CMAKE_MATCH_1}")
    endif()
endif()
if(NOT _YOLO_CANN_VERSION)
    message(WARNING "yolo_v5_detection_output: CANN version not detected, build it anyway.")
endif()
if(_YOLO_CANN_VERSION AND _YOLO_CANN_VERSION VERSION_LESS _YOLO_MIN_CANN_VERSION)
    message(STATUS "yolo_v5_detection_output: CANN ${_YOLO_CANN_VERSION} < ${_YOLO_MIN_CANN_VERSION}, skip building this operator.")
    get_filename_component(OP_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
    if(NEED_COMPILE_OPS AND (NOT OP_NAME IN_LIST NEED_COMPILE_OPS))
        return()
    endif()
    if(NOT OP_NAME IN_LIST COMPILED_OPS)
        set(COMPILED_OPS
            ${COMPILED_OPS} ${OP_NAME}
            CACHE STRING "Compiled Ops" FORCE
          )
    endif()
    add_opbase_modules()
    return()
endif()
unset(_YOLO_CANN_VERSION)
unset(_YOLO_VERSION_INFO)
unset(_YOLO_VERSION_MATCH)

set(_YOLO_SAVED_CU ${ASCEND_COMPUTE_UNIT})
set(ASCEND_COMPUTE_UNIT "ascend950")
enable_pypto_kernel(yolo_v5_detection_output)
set(ASCEND_COMPUTE_UNIT ${_YOLO_SAVED_CU})

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(NOT ENABLE_TEST AND NOT BENCHMARK)
    list(REMOVE_ITEM CURRENT_DIRS tests)
endif()
foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()

add_all_modules_sources(OPTYPE yolo_v5_detection_output ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})
