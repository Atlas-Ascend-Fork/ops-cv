# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

skip_aicpu_kernel("roi_pooling_with_arg_max" "${ASCEND_OP_NAME}")

if(SKIP_FLAG)
  return()
endif()

if (BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
  if (NOT (UT_TEST_ALL OR OP_KERNEL_AICPU_UT))
    set(CMAKE_CXX_COMPILER ${ASCEND_DIR}/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++)
  endif()

  check_aicpu_builtin_pkg_allowed(roi_pooling_with_arg_max)

  if (ENABLE_CUSTOM OR _AICPU_BUILTIN_PKG_ALLOWED)
    # aicpu op_def
    file(GLOB_RECURSE OP_DEF_FILE ${CMAKE_CURRENT_SOURCE_DIR}/*_aicpu_def.cpp)
    set_property(GLOBAL APPEND PROPERTY AICPU_OP_DEF_FILES ${OP_DEF_FILE})

    # aicpu cust kernel
    file(GLOB AICPU_SRC ${CMAKE_CURRENT_SOURCE_DIR}/*_aicpu.cpp)
    message(STATUS "[roi_pooling_with_arg_max] Found aicpu sources: ${AICPU_SRC}, ascend dir: ${ASCEND_DIR}, ophsot name: ${OPHOST_NAME}")

    set(OBJ_NAME roi_pooling_with_arg_max_cust_obj)
    add_aicpu_cust_kernel_modules(${OBJ_NAME})
    target_sources(${OBJ_NAME} PRIVATE ${AICPU_SRC})
  endif()
endif()

if(UT_TEST_ALL OR OP_KERNEL_AICPU_UT)
    AddAicpuOpTestCase(roi_pooling_with_arg_max)
endif()
