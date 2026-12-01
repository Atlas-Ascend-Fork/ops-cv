# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if(UT_TEST_ALL OR OP_KERNEL_UT)
    list(FIND ASCEND_OP_NAME connected_components_with_stats cc_op_index)
    if(NOT "${ASCEND_OP_NAME}" STREQUAL "" AND cc_op_index EQUAL -1)
        return()
    endif()
    # ConnectedComponentsWithStats shares a plain C++ tiling struct with its host. Register the
    # test object directly: the legacy AddOpTestCase reflection generator
    # expects a registered TilingData class and non-experimental kernel paths.
    foreach(cc_soc IN ITEMS Ascend910B1 Ascend910_9391)
        find_value_by_key("${SHORT_NAME_LIST}" "${FULL_NAME_LIST}" "${ASCEND_COMPUTE_UNIT}" cc_selected)
        string(TOLOWER "${cc_soc}" cc_lower)
        string(TOLOWER "${cc_selected}" cc_selected_lower)
        string(TOLOWER "${ASCEND_COMPUTE_UNIT}" cc_compute_lower)
        if(ASCEND_COMPUTE_UNIT AND NOT cc_lower STREQUAL cc_selected_lower AND NOT cc_lower STREQUAL cc_compute_lower)
            continue()
        endif()
        set(cc_target connected_components_with_stats_${cc_soc}_cases_obj)
        add_library(${cc_target} OBJECT test_connected_components_with_stats_kernel.cpp)
        target_include_directories(${cc_target} PRIVATE ${PROJECT_SOURCE_DIR} ${OP_TILING_INCLUDE})
        target_link_libraries(${cc_target} PRIVATE
            $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17> tikicpulib::${cc_soc} GTest::gtest)
        set(cc_cases ${OP_KERNEL_MODULE_NAME}_${cc_soc}_cases_obj)
        if(NOT TARGET ${cc_cases})
            add_library(${cc_cases} OBJECT)
        endif()
        target_sources(${cc_cases} PRIVATE $<TARGET_OBJECTS:${cc_target}>)
        target_link_libraries(${cc_cases} PRIVATE
            $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17> $<TARGET_OBJECTS:${cc_target}>)
        list(APPEND fastOpTestSocVersions ${cc_soc})
    endforeach()
    list(REMOVE_DUPLICATES fastOpTestSocVersions)
    set(fastOpTestSocVersions ${fastOpTestSocVersions} CACHE STRING "fastOp Test SocVersions" FORCE)
endif()
