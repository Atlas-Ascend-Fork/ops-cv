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
if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(UT_NAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    # add_modules_ut_sources(UT_NAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950")
        add_modules_ut_sources(UT_NAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}/*)
        set(_resize_op_selected TRUE)
        if(NOT "${ASCEND_OP_NAME}" STREQUAL "" AND NOT resize_nearest_neighbor_v2 IN_LIST ASCEND_OP_NAME)
            set(_resize_op_selected FALSE)
        endif()
        if(_resize_op_selected AND TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
            add_library(resize_nearest_neighbor_v2_arch51_ut SHARED
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/arch51/resize_nearest_neighbor_v2_tiling_base.cpp
                $<$<TARGET_EXISTS:${COMMON_NAME}_obj>:$<TARGET_OBJECTS:${COMMON_NAME}_obj>>
                $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
            )
            target_include_directories(resize_nearest_neighbor_v2_arch51_ut PRIVATE ${OP_TILING_INCLUDE})
            target_compile_definitions(resize_nearest_neighbor_v2_arch51_ut PRIVATE
                OPS_UTILS_LOG_SUB_MOD_NAME="OP_TILING"
                OP_SUBMOD_NAME="OPS_CV"
                LOG_CPP
                google=ascend_private
            )
            target_compile_options(resize_nearest_neighbor_v2_arch51_ut PRIVATE -fno-strict-aliasing)
            target_link_libraries(resize_nearest_neighbor_v2_arch51_ut PRIVATE
                $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
                $<BUILD_INTERFACE:dlog_headers>
                tiling_api
                unified_dlog
                mmpa
                c_sec
            )
            target_link_options(resize_nearest_neighbor_v2_arch51_ut PRIVATE "-Wl,-Bsymbolic")
            target_link_directories(resize_nearest_neighbor_v2_arch51_ut PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)
            target_sources(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/arch51/test_resize_nearest_neighbor_v2_tiling_arch51.cpp)
            target_link_libraries(${OP_TILING_MODULE_NAME}_cases_obj INTERFACE resize_nearest_neighbor_v2_arch51_ut)
        endif()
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
