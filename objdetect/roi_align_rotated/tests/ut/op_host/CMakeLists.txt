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
if(UT_TEST_ALL OR OP_HOST_UT)
    # tiling 用例按构建 soc 选目录：与 op_host/arch22|arch35 的 TILING_DIR 选编一一对应，
    # 保证用例与链接进 UT 的 tiling 实现同侧（tiling 注册经 IMPL_OP_OPTILING 全局表解析）
    if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950" OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend960dt" OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend960pr")
        add_modules_ut_sources(UT_NAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}/arch35)
    else()
        add_modules_ut_sources(UT_NAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
    add_modules_ut_sources(UT_NAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    # errmsg UT cases read raw messages from liberror_manager.so; both cases targets are
    # created unconditionally above (tiling dir always resolves, infershape dir is flat),
    # so only the ASCEND_OP_NAME guard is needed (rgb2_yuv422 precedent, see 7adc110e).
    if("${ASCEND_OP_NAME}" STREQUAL "" OR "roi_align_rotated" IN_LIST ASCEND_OP_NAME)
        target_link_libraries(${OP_TILING_MODULE_NAME}_cases_obj PUBLIC error_manager)
        target_link_libraries(${OP_INFERSHAPE_MODULE_NAME}_cases_obj PUBLIC error_manager)
    endif()
endif()

if(NOT (UT_TEST_ALL OR OP_API_UT))
    list(REMOVE_ITEM CURRENT_DIRS op_api)
endif()

foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()
