# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

if(UT_TEST_ALL OR OP_HOST_UT)
  ## set variables
  set(OP_HOST_UT_EXE ${PKG_NAME}_op_host_ut)

  ## add optiling ut cases static lib: libcv_op_tiling_ut_cases.a
  add_optiling_ut_modules(${OP_TILING_MODULE_NAME})

  ## add opinfershape ut cases static lib: libcv_op_infershape_ut_cases.a
  add_infershape_ut_modules(${OP_INFERSHAPE_MODULE_NAME})

  ## add op framework ut cases static lib: libcv_op_framework_ut_cases.a
  add_framework_ut_modules(${OP_FRAMEWORK_MODULE_NAME})

  ## Expose the grid_sample tiling objects to direct white-box tests (DAV_5162 routing)
  ## without changing the production shared-library layout used by registry-based tests.
  set(GRID_SAMPLE_UT_TILING_OBJ "")
  set(GRID_SAMPLE_UT_SUPPORT_OBJ "")
  list(FIND ASCEND_OP_NAME grid_sample _grid_sample_op_index)
  if("${ASCEND_OP_NAME}" STREQUAL "" OR NOT _grid_sample_op_index EQUAL -1)
    add_library(cv_grid_sample_ut_tiling_obj OBJECT
        ${PROJECT_SOURCE_DIR}/image/grid_sample/op_host/grid_sample_tiling.cpp
        ${PROJECT_SOURCE_DIR}/image/grid_sample/op_host/grid_sample_tiling_arch35.cpp
    )
    target_include_directories(cv_grid_sample_ut_tiling_obj PRIVATE ${OP_TILING_INCLUDE})
    target_compile_definitions(cv_grid_sample_ut_tiling_obj PRIVATE
        OPS_UTILS_LOG_SUB_MOD_NAME="OP_TILING"
        OP_SUBMOD_NAME="OPS_CV"
        LOG_CPP
        google=ascend_private
    )
    target_compile_options(cv_grid_sample_ut_tiling_obj PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden)
    target_link_libraries(cv_grid_sample_ut_tiling_obj PRIVATE $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>)
    set(GRID_SAMPLE_UT_TILING_OBJ "$<TARGET_OBJECTS:cv_grid_sample_ut_tiling_obj>")
    set(GRID_SAMPLE_UT_SUPPORT_OBJ
        "$<$<TARGET_EXISTS:${COMMON_NAME}_obj>:$<TARGET_OBJECTS:${COMMON_NAME}_obj>>"
        "$<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>"
    )
  endif()

  ## add ophost source so: libophost_cv_ut.so
  add_library(${OPHOST_NAME}_ut SHARED
      $<$<TARGET_EXISTS:${OPHOST_NAME}_infer_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_infer_obj>>
      $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>>
      $<$<TARGET_EXISTS:${COMMON_NAME}_obj>:$<TARGET_OBJECTS:${COMMON_NAME}_obj>>
      $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
      $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
      $<$<TARGET_EXISTS:opbase_tiling_objs>:$<TARGET_OBJECTS:opbase_tiling_objs>>
  )
  target_link_libraries(${OPHOST_NAME}_ut PRIVATE
      $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
      c_sec
      -Wl,--no-as-needed
      register
      -Wl,--as-needed
      -Wl,--whole-archive
          rt2_registry_static
      -Wl,--no-whole-archive
      tiling_api
      unified_dlog
      mmpa
  )
  # Bind operator registration and the registry exported by this library to the same RT2 instance.
  target_link_options(${OPHOST_NAME}_ut PRIVATE "LINKER:-Bsymbolic")
  target_link_directories(${OPHOST_NAME}_ut PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)

  ## add ophost ut exe:  cv_op_host_ut
  add_executable(${OP_HOST_UT_EXE}
      test_op_host_main.cpp
      ${GRID_SAMPLE_UT_TILING_OBJ}
      ${GRID_SAMPLE_UT_SUPPORT_OBJ}
  )
  target_compile_definitions(${OP_HOST_UT_EXE} PRIVATE LOG_CPP)
  target_compile_options(${OP_HOST_UT_EXE} PUBLIC -fPIE -fno-access-control)
  add_dependencies(${OP_HOST_UT_EXE} ${OPHOST_NAME}_ut)
  target_link_libraries(${OP_HOST_UT_EXE} PRIVATE ${OPHOST_NAME}_ut)
  target_include_directories(${OP_HOST_UT_EXE} PRIVATE
      ${ASCEND_DIR}/pkg_inc
      )
  target_link_directories(${OP_HOST_UT_EXE} PRIVATE
      ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64
      )
  target_link_libraries(${OP_HOST_UT_EXE} PRIVATE
      $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
      -Wl,--whole-archive
          ${OP_TILING_MODULE_NAME}_cases
          ${OP_INFERSHAPE_MODULE_NAME}_cases
          ${OP_FRAMEWORK_MODULE_NAME}_cases
      -Wl,--no-whole-archive
      -Wl,--no-as-needed
          metadef
          unified_dlog
          tiling_api
      -Wl,--as-needed
      register
      opp_registry
      graph
      platform
      GTest::gtest
      graph_base
      ${CMAKE_DL_LIBS}
  )
  if(NOT "${GRID_SAMPLE_UT_TILING_OBJ}" STREQUAL "")
    target_link_libraries(${OP_HOST_UT_EXE} PRIVATE tiling_api)
  endif()

  ## exec ophost ut exe
  if(ENABLE_UT_EXEC)
    if(ENABLE_ASAN)
      execute_process(
        COMMAND ${CMAKE_C_COMPILER} -print-file-name=libasan.so
        OUTPUT_VARIABLE LIBASAN_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE result
      )
      if(NOT result EQUAL 0)
        message(FATAL_ERROR "compiler not support asan, please disable asan")
      endif()

      execute_process(
        COMMAND ${CMAKE_C_COMPILER} -print-file-name=libstdc++.so
        OUTPUT_VARIABLE LIBSTDC_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE stdc_result
      )
      if(NOT stdc_result EQUAL 0)
        message(FATAL_ERROR "not find libstdc++.so, please confirm.")
      endif()

      add_custom_command(
        TARGET ${OP_HOST_UT_EXE}
        POST_BUILD
        COMMAND
          ${CMAKE_COMMAND} -E env LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}
          LD_PRELOAD=${LIBASAN_PATH}:${LIBSTDC_PATH}
          ASAN_OPTIONS=detect_leaks=0 $<TARGET_FILE:${OP_HOST_UT_EXE}>
        COMMENT "Run ops op_host utest with asan"
        )
    else()
      add_custom_command(
        TARGET ${OP_HOST_UT_EXE}
        POST_BUILD
        COMMAND
          ${CMAKE_COMMAND} -E env LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH} $<TARGET_FILE:${OP_HOST_UT_EXE}>
        COMMENT "Run ops op_host utest"
        )
    endif()
  endif()

  if(ENABLE_VALGRIND)
    add_custom_command(
      TARGET ${OP_HOST_UT_EXE}
      POST_BUILD
      COMMAND
        ${CMAKE_COMMAND} -E env LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH} && valgrind --undef-value-errors=no
        --leak-check=full $<TARGET_FILE:${OP_HOST_UT_EXE}>
      COMMENT "Run ops op_host utest by valgrind"
      )
  endif()
endif()
