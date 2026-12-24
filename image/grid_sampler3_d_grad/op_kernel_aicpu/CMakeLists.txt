# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

if(DISABLE_AICPU)
  return()
endif()

list(FIND ASCEND_OP_NAME grid_sampler3_d_grad op_index)
if(ASCEND_OP_NAME AND op_index EQUAL -1)
  return()
endif()

if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
  check_aicpu_builtin_pkg_allowed(grid_sampler3_d_grad)
  if(ENABLE_CUSTOM OR _AICPU_BUILTIN_PKG_ALLOWED)
    if(NOT (UT_TEST_ALL OR OP_KERNEL_AICPU_UT))
      set(CMAKE_CXX_COMPILER "${ASCEND_DIR}/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++")
    endif()
    set_property(GLOBAL APPEND PROPERTY AICPU_OP_DEF_FILES
      "${CMAKE_CURRENT_SOURCE_DIR}/grid_sampler3_d_grad_aicpu_def.cpp")
    add_aicpu_cust_kernel_modules(grid_sampler3_d_grad_cust_obj)
    target_sources(grid_sampler3_d_grad_cust_obj PRIVATE grid_sampler3_d_grad_aicpu.cpp)
  endif()
endif()

if(UT_TEST_ALL OR OP_KERNEL_AICPU_UT)
  AddAicpuOpTestCase(grid_sampler3_d_grad)
endif()
