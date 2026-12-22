# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(NOT ENABLE_TEST AND NOT BENCHMARK)
    list(REMOVE_ITEM CURRENT_DIRS tests)
endif()
# op_host/ 和 op_graph/ 由 add_all_modules_sources 统一处理，不走子目录遍历避免重复注册
list(REMOVE_ITEM CURRENT_DIRS op_host op_graph)
foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()

# 跨代隔离：ascend910b/ascend910_93 用 op_host/ 顶层 tiling（5HD），
# ascend950/ascend350/ascend960dt/ascend960pr 额外编入 op_host/arch35/ tiling（ND）。
# add_all_modules_sources 按 npuArch 匹配 tiling 目录，ascend950 与 ascend350 同为 dav_3510，
# ascend960dt/ascend960pr 分别为 dav_9201/dav_9202，均命中 arch35 目录；
# ascend910b/ascend910_93 命中 arch22 目录（仅顶层 tiling）。
set(SUPPORT_COMPUTE_UNIT
    "ascend910b" "ascend910_93"
    "ascend950" "ascend350" "ascend960dt" "ascend960pr"
)
set(SUPPORT_TILING_DIR
    "arch22" "arch22"
    "arch35" "arch35" "arch35" "arch35"
)
add_all_modules_sources(
    AUTO_UT
    OPTYPE three_interpolate_backward
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DISABLE_IN_OPP TRUE
)
add_kernel_sources(
    KERNEL_SRC three_interpolate_backward_apt.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    AUTO_SYNC false
    OPTIONS "--cce-prec-div=true"
)

# arch35 tiling 仅在 arch35 构建中编入，_tiling.cpp 用 ENABLE_ARCH35_TILING 守卫防止非 arch35
# 构建引用未编入的 Tiling4ThreeInterpolateBackwardRegbase 符号。
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950"
   OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend350"
   OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend960dt"
   OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend960pr")
    if(TARGET ${OPHOST_NAME}_tiling_obj)
        target_compile_definitions(${OPHOST_NAME}_tiling_obj PRIVATE ENABLE_ARCH35_TILING)
    endif()
endif()
