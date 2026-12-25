# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

# ascend310p/910/910_93/910b/kirin 共用 arch22 通用 tiling；ascend950 使用 arch35 专属 tiling。
# COMPUTE_UNIT 与 TILING_DIR 按位置一一配对，构建时按 ASCEND_COMPUTE_UNIT 选编对应目录，包内互斥、无运行时分发。
set(SUPPORT_COMPUTE_UNIT "ascend310p" "ascend910" "ascend910_93" "ascend910b" "kirin9030" "kirinx90" "dav_3510" "dav_9201" "dav_9202")
set(SUPPORT_TILING_DIR "arch22" "arch22" "arch22" "arch22" "arch22" "arch22" "arch35" "arch35" "arch35")
add_all_modules_sources(OPTYPE roi_align_rotated ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})

if(COMMAND add_kernel_sources)
add_kernel_sources(
    KERNEL_SRC roi_align_rotated.cpp
    COMPUTE_UNITS ascend310p ascend910 ascend910_93 ascend910b kirin9030 kirinx90
    AUTO_SYNC true
)
add_kernel_sources(
    KERNEL_SRC roi_align_rotated_apt.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    AUTO_SYNC true
)
endif()
