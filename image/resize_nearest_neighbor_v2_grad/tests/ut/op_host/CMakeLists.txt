# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(UT_TEST_ALL OR OP_HOST_UT)
    # add_modules_ut_sources(UT_NAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950")
        add_modules_ut_sources(UT_NAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}/*)
        # EZ1008 预定义码表在 UT 进程中不会自动注册（libnnopbase 装载不触发注册），由用例内按目标版本注册项原文注入，见 test_resize_nearest_neighbor_v2_grad_tiling.cpp
        if(TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
            target_link_libraries(${OP_TILING_MODULE_NAME}_cases_obj PUBLIC error_manager)
        endif()
    endif()
    add_modules_ut_sources(UT_NAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    if(TARGET ${OP_INFERSHAPE_MODULE_NAME}_cases_obj)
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
