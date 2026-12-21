# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(NOT ENABLE_TEST AND NOT BENCHMARK)
    list(REMOVE_ITEM CURRENT_DIRS tests)
endif()
foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()

# Keep the existing Host tiling implementation for 910B/910_93 and select the
# dedicated arch35 implementation only for Ascend 950. Keeping both sources in
# architecture directories prevents duplicate IMPL_OP_OPTILING registration.
set(SUPPORT_COMPUTE_UNIT "ascend910b" "ascend910_93" "dav_3510" "dav_9201" "dav_9202")
set(SUPPORT_TILING_DIR "arch22" "arch22" "arch35" "arch35" "arch35")
add_all_modules_sources(
    OPTYPE rasterizer
    ACLNNTYPE aclnn
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
)

add_kernel_sources(
    KERNEL_SRC rasterizer_apt.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    AUTO_SYNC false
)
