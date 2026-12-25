# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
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

foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()

# 设置算子定义时支持的芯片类型
set(SUPPORT_COMPUTE_UNIT "dav_3510" "dav_9201" "dav_9202")
# 设置每种芯片类型对应的tiling文件目录，即采用op_host目录下哪个文件夹下的tiling文件编译
set(SUPPORT_TILING_DIR "arch35" "arch35" "arch35")
# aclnn_exclude：使用自定义 aclnn 接口（op_api/aclnn_to_absolute_b_box），reversed_box 为算子属性
add_all_modules_sources(OPTYPE to_absolute_b_box ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
                        TILING_DIR ${SUPPORT_TILING_DIR})

if(COMMAND add_kernel_sources)
add_kernel_sources(
    KERNEL_SRC to_absolute_b_box_apt.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
)
endif()
