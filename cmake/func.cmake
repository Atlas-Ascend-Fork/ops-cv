# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------


# 为target link依赖库 usage: add_modules(MODE SUB_LIBS EXTERNAL_LIBS) SUB_LIBS 为内部创建的target, EXTERNAL_LIBS为外部依赖的target
function(add_modules)
  set(oneValueArgs MODE)
  set(multiValueArgs TARGETS SUB_LIBS EXTERNAL_LIBS)

  cmake_parse_arguments(ARGS "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  foreach(target ${ARGS_TARGETS})
    if(TARGET ${target} AND TARGET ${ARGS_SUB_LIBS})
      target_link_libraries(${target} ${ARGS_MODE} ${ARGS_SUB_LIBS})
    endif()
    if(TARGET ${target} AND ARGS_EXTERNAL_LIBS)
      target_link_libraries(${target} ${ARGS_MODE} ${ARGS_EXTERNAL_LIBS})
    endif()
  endforeach()
endfunction()

# 添加opbase object
function(add_opbase_modules)
  if(TARGET opbase_infer_objs OR TARGET opbase_tiling_objs OR TARGET opbase_util_objs)
    return()
  endif()
  file(GLOB_RECURSE OPS_BASE_INFER_SRC
    ${OPBASE_SOURCE_PATH}/src/op_common/op_host/infershape_broadcast_util.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/op_host/infershape_elewise_util.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/op_host/infershape_reduce_util.cpp
  )

  file(GLOB_RECURSE OPS_BASE_TILING_SRC
    ${OPBASE_SOURCE_PATH}/src/op_common/atvoss/elewise/*.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/atvoss/broadcast/*.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/atvoss/reduce/*.cpp
  )

  file(GLOB_RECURSE OPS_BASE_UTIL_SRC
    ${OPBASE_SOURCE_PATH}/src/op_common/op_host/util/*.cpp
    ${OPBASE_SOURCE_PATH}/src/op_common/log/*.cpp
  )

  if(OPS_BASE_INFER_SRC)
    add_library(opbase_infer_objs OBJECT ${OPS_BASE_INFER_SRC})
    target_include_directories(opbase_infer_objs PRIVATE ${OP_PROTO_INCLUDE})
    target_compile_options(opbase_infer_objs
        PRIVATE
        $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
        -fvisibility=hidden
    )
    target_link_libraries(
      opbase_infer_objs
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
      )
  endif()

  if(OPS_BASE_TILING_SRC)
    add_library(opbase_tiling_objs OBJECT ${OPS_BASE_TILING_SRC})
    target_include_directories(opbase_tiling_objs PRIVATE ${OP_TILING_INCLUDE})
    target_compile_options(opbase_tiling_objs
        PRIVATE
        $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                        -fvisibility=hidden -fno-strict-aliasing
    )
    target_link_libraries(
      opbase_tiling_objs
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              tiling_api
      )
  endif()

  if(OPS_BASE_UTIL_SRC)
    add_library(opbase_util_objs OBJECT ${OPS_BASE_UTIL_SRC})
    target_include_directories(opbase_util_objs PRIVATE ${OP_TILING_INCLUDE} ${ASCEND_DIR}/pkg_inc)
    target_compile_options(opbase_util_objs
        PRIVATE
        $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
        -fvisibility=hidden
    )
    target_link_libraries(
      opbase_util_objs
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
      )
  endif()
endfunction()

# 添加infer object
function(add_infer_modules)
  if(NOT TARGET ${OPHOST_NAME}_infer_obj)
    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      npu_op_library(${OPHOST_NAME}_infer_obj GRAPH)
    else()
      add_library(${OPHOST_NAME}_infer_obj OBJECT)
    endif()
    target_include_directories(${OPHOST_NAME}_infer_obj PRIVATE ${OP_PROTO_INCLUDE})
    target_compile_definitions(
      ${OPHOST_NAME}_infer_obj PRIVATE OPS_UTILS_LOG_SUB_MOD_NAME="OP_PROTO" OP_SUBMOD_NAME="OPS_CV"
                                       $<$<BOOL:${ENABLE_TEST}>:ASCEND_OPSPROTO_UT> LOG_CPP
      )
    target_compile_options(
      ${OPHOST_NAME}_infer_obj PRIVATE $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                       -fvisibility=hidden
      )
    target_link_libraries(
      ${OPHOST_NAME}_infer_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
              $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
      )
  endif()
endfunction()

# 添加tiling object
function(add_tiling_modules)
  if(NOT TARGET ${OPHOST_NAME}_tiling_obj)
    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      npu_op_library(${OPHOST_NAME}_tiling_obj TILING)
    else()
      add_library(${OPHOST_NAME}_tiling_obj OBJECT)
    endif()
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${OP_TILING_INCLUDE})
    target_compile_definitions(
      ${OPHOST_NAME}_tiling_obj PRIVATE OPS_UTILS_LOG_SUB_MOD_NAME="OP_TILING" OP_SUBMOD_NAME="OPS_CV"
                                        $<$<BOOL:${ENABLE_TEST}>:ASCEND_OPTILING_UT> LOG_CPP
      )
    target_compile_options(
      ${OPHOST_NAME}_tiling_obj PRIVATE $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                        -fvisibility=hidden -fno-strict-aliasing
      )
    target_link_libraries(
      ${OPHOST_NAME}_tiling_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:${COMMON_NAME}_obj>:$<TARGET_OBJECTS:${COMMON_NAME}_obj>>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
              $<$<TARGET_EXISTS:opbase_tiling_objs>:$<TARGET_OBJECTS:opbase_tiling_objs>>
              tiling_api
      )
  endif()
endfunction()

# 添加opapi object
function(add_opapi_modules)
  if(NOT TARGET ${OPHOST_NAME}_opapi_obj)
    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      npu_op_library(${OPHOST_NAME}_opapi_obj ACLNN)
    else()
      add_library(${OPHOST_NAME}_opapi_obj OBJECT)
    endif()
    unset(opapi_ut_depends_inc)
    if(ENABLE_TEST)
      set(opapi_ut_depends_inc ${UT_PATH}/op_api/stub)
    endif()
    target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE
            ${opapi_ut_depends_inc}
            ${OPAPI_INCLUDE})
    target_compile_options(${OPHOST_NAME}_opapi_obj PRIVATE -Dgoogle=ascend_private -DACLNN_LOG_FMT_CHECK)
    target_compile_definitions(${OPHOST_NAME}_opapi_obj PRIVATE LOG_CPP)
    target_link_libraries(
      ${OPHOST_NAME}_opapi_obj
      PUBLIC $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
      PRIVATE $<BUILD_INTERFACE:adump_headers> $<BUILD_INTERFACE:dlog_headers>
      $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
      )
  endif()
endfunction()

# determine whether aicpu kernels skip the processing.
function(skip_aicpu_kernel op_type ascend_op_name)
  set(SKIP_FLAG FALSE PARENT_SCOPE)

  if(DISABLE_AICPU)
    message(STATUS "disable aicpu kernel ${op_type}, skip it.")
    set(SKIP_FLAG TRUE PARENT_SCOPE)
    return()
  endif()

  if(NOT "${ascend_op_name}" STREQUAL "")
    set(_ascend_op_name_tmp "${ascend_op_name}")
    separate_arguments(_ascend_op_name_tmp)

    list(FIND _ascend_op_name_tmp "${op_type}" _index)
    if(_index EQUAL -1)
      message(STATUS "[${op_type}] skipped, not in ascend_op_name list: ${ascend_op_name}")
      set(SKIP_FLAG TRUE PARENT_SCOPE)
      return()
    else()
      message(STATUS "[${op_type}] selected, in ascend_op_name list: ${ascend_op_name}")
    endif()
  endif()
endfunction()

# AICPU built-in package manifest: check whether <op_name> is allowed into the built-in package.
# Only gates device-side AICPU packaging (op_def/json + kernel .so); host constant folding
# and UT are not affected. ENABLE_CUSTOM bypasses the manifest.
# Sets _AICPU_BUILTIN_PKG_ALLOWED (TRUE/FALSE) in the caller's scope.
function(check_aicpu_builtin_pkg_allowed op_name)
  set(_allowed FALSE)
  if(AICPU_BUILTIN_PACKAGE_FORCE_ALL)
    set(_allowed TRUE)
  else()
    foreach(_entry ${AICPU_BUILTIN_PACKAGE_MANIFEST})
      if(_entry STREQUAL "${op_name}=ON")
        set(_allowed TRUE)
        break()
      endif()
    endforeach()
  endif()
  if(_allowed)
    message(STATUS "[${op_name}] allowed in AICPU built-in package by manifest")
  endif()
  set(_AICPU_BUILTIN_PKG_ALLOWED ${_allowed} PARENT_SCOPE)
endfunction()

function(add_aicpu_kernel_modules)
  message(STATUS "add_aicpu_kernel_modules")
  if(NOT TARGET ${OPHOST_NAME}_aicpu_obj)
    add_library(${OPHOST_NAME}_aicpu_obj OBJECT)
    set_target_properties(${OPHOST_NAME}_aicpu_obj PROPERTIES CANN_GLIBCXX_USE_CXX11_ABI 1)
    target_include_directories(${OPHOST_NAME}_aicpu_obj PRIVATE ${AICPU_INCLUDE})
    target_compile_definitions(
      ${OPHOST_NAME}_aicpu_obj PRIVATE _FORTIFY_SOURCE=2 google=ascend_private
                                       $<$<BOOL:${ENABLE_TEST}>:ASCEND_AICPU_UT>
      )
    target_compile_options(
      ${OPHOST_NAME}_aicpu_obj PRIVATE $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                       -fvisibility=hidden ${AICPU_DEFINITIONS}
      )
    target_link_libraries(
      ${OPHOST_NAME}_aicpu_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
      )
  endif()
endfunction()

function(add_aicpu_cust_kernel_modules target_name)
  message(STATUS "add_aicpu_cust_kernel_modules for ${target_name}")
  if(NOT TARGET ${target_name})
    add_library(${target_name} OBJECT)
    set_target_properties(${target_name} PROPERTIES CANN_GLIBCXX_USE_CXX11_ABI 1)
    target_include_directories(${target_name} PRIVATE ${AICPU_INCLUDE})
    target_compile_definitions(
      ${target_name} PRIVATE
                    _FORTIFY_SOURCE=2
                    google=ascend_private
                    $<$<BOOL:${ENABLE_TEST}>:ASCEND_AICPU_UT>
      )
    target_compile_options(
      ${target_name} PRIVATE
                    $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                    -fvisibility=hidden ${AICPU_DEFINITIONS}
      )
    target_link_libraries(
      ${target_name}
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              -Wl,--no-whole-archive
              Eigen3::Eigen
      )
    if (NOT ${target_name} IN_LIST AICPU_CUST_OBJ_TARGETS)
      set(AICPU_CUST_OBJ_TARGETS ${AICPU_CUST_OBJ_TARGETS} ${target_name} CACHE INTERNAL "All aicpu cust obj targets")
    endif()
  endif()
endfunction()

# Compiles aicpu source as OBJECT for host side.
# Collects into AICPU_HOST_OBJ_TARGETS; linking into libopconstant_folding_cv.so
# is done in symbol.cmake gen_aicpu_const_symbol().
function(add_aicpu_host_kernel_modules host_target_name)
  message(STATUS "add aicpu host kernel modules for ${host_target_name}")
  if(NOT TARGET ${host_target_name})
    add_library(${host_target_name} OBJECT)
    target_include_directories(${host_target_name} PRIVATE
        ${AICPU_INCLUDE}
        ${CANN_3RD_LIB_PATH}/eigen
    )
    target_compile_definitions(
      ${host_target_name} PRIVATE
                    _FORTIFY_SOURCE=2
                    google=ascend_private
                    OPS_CV_AICPU_HOST_KERNEL
      )
    target_compile_options(
      ${host_target_name} PRIVATE
                    -Dgoogle=ascend_private
                    -fvisibility=hidden ${AICPU_DEFINITIONS}
      )
    target_link_libraries(
      ${host_target_name}
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              Eigen3::Eigen
      )
    if (NOT ${host_target_name} IN_LIST AICPU_HOST_OBJ_TARGETS)
      set(AICPU_HOST_OBJ_TARGETS
          ${AICPU_HOST_OBJ_TARGETS} ${host_target_name}
          CACHE INTERNAL "All aicpu host builtin obj targets")
    endif()
  endif()
endfunction()

function(add_aicpu_utils_modules)
  add_aicpu_cust_kernel_modules(utils_cust_obj)
  target_sources(utils_cust_obj PRIVATE ${OPS_CV_DIR}/common/src/common/allocator_utils.cpp)
endfunction()

function(add_op_graph_modules)
  if(NOT TARGET ${OP_GRAPH_NAME}_obj)
    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      npu_op_library(${OP_GRAPH_NAME}_obj GRAPH)
    else()
      add_library(${OP_GRAPH_NAME}_obj OBJECT)
    endif()
    add_dependencies(${OP_GRAPH_NAME}_obj json)
    target_include_directories(${OP_GRAPH_NAME}_obj PRIVATE
      ${OP_PROTO_INCLUDE}
      ${PROJECT_SOURCE_DIR}/common/inc
      ${JSON_INCLUDE_DIR}
      ${JSON_INSTALL_PATH}/include
      ${ASCEND_DIR}/include
      ${ASCEND_DIR}/include/external
      ${ASCEND_DIR}/include/exe_graph
      ${ASCEND_DIR}/include/base/context_builder
      ${ASCEND_DIR}/include/ge
    )
    target_compile_definitions(${OP_GRAPH_NAME}_obj PRIVATE OPS_UTILS_LOG_SUB_MOD_NAME="OP_GRAPH" LOG_CPP)

    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      target_compile_options(
        ${OP_GRAPH_NAME}_obj PRIVATE -Dgoogle=ascend_private -fvisibility=hidden
      )
    else()
      target_compile_options(
        ${OP_GRAPH_NAME}_obj PRIVATE $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                       -fvisibility=hidden
      )
    endif()
    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      target_link_libraries(
      ${OP_GRAPH_NAME}_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
              $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
              metadef
              graph
              register
              ge_compiler
      )
    else()
      target_link_libraries(
      ${OP_GRAPH_NAME}_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
              $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
              $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
      )
    endif()
  endif()
endfunction()

# usage: add_modules_sources(OPTYPE ACLNNTYPE) ACLNNTYPE 支持类型aclnn/aclnn_inner/aclnn_exclude OPTYPE 和 ACLNNTYPE
# 需一一对应
macro(add_modules_sources)
  set(multiValueArgs OPTYPE ACLNNTYPE)

  cmake_parse_arguments(MODULE "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  add_opbase_modules()
  # opapi l0 默认全部编译
  file(GLOB OPAPI_L0_SRCS ${SOURCE_DIR}/op_api/*.cpp)
  list(FILTER OPAPI_L0_SRCS EXCLUDE REGEX "aclnn_")
  if(OPAPI_L0_SRCS)
    add_opapi_modules()
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${OPAPI_L0_SRCS})
  endif()

  # 获取算子层级目录名称，判断是否编译该算子
  get_filename_component(PARENT_DIR ${SOURCE_DIR} DIRECTORY)
  get_filename_component(OP_NAME ${PARENT_DIR} NAME)
  list(FIND ASCEND_OP_NAME ${OP_NAME} INDEX)

  if("add_example_aicpu" IN_LIST ASCEND_OP_NAME AND "${OP_NAME}" STREQUAL "add_example")
    set(INDEX 0)
  endif()

  if(NOT "${ASCEND_OP_NAME}" STREQUAL "" AND INDEX EQUAL -1)
    # ASCEND_OP_NAME 为空表示全部编译
    return()
  endif()

  if(OP_NAME IN_LIST COMPILED_OPS)
    # 已经编译过，忽略
    message(STATUS "already compiled ${OP_NAME}, skip")
    return()
  endif()

  # 记录全局的COMPILED_OPS和COMPILED_OP_DIRS，其中COMPILED_OP_DIRS只记录到算子名，例如image/crop_and_resize
  set(COMPILED_OPS
      ${COMPILED_OPS} ${OP_NAME}
      CACHE STRING "Compiled Ops" FORCE
    )
  set(COMPILED_OP_DIRS
      ${COMPILED_OP_DIRS} ${PARENT_DIR}
      CACHE STRING "Compiled Ops Dirs" FORCE
    )

  file(GLOB OPAPI_HEADERS ${SOURCE_DIR}/op_api/aclnn_*.h)
  if(OPAPI_HEADERS)
    target_sources(${OPHOST_NAME}_aclnn_exclude_headers INTERFACE ${OPAPI_HEADERS})
  endif()

  file(GLOB OPAPI_L2_SRCS ${SOURCE_DIR}/op_api/aclnn_*.cpp)
  if(OPAPI_L2_SRCS)
    add_opapi_modules()
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${OPAPI_L2_SRCS})
  endif()

  file(GLOB OPINFER_SRCS ${SOURCE_DIR}/*_infershape*.cpp)
  if(OPINFER_SRCS)
    add_infer_modules()
    target_sources(${OPHOST_NAME}_infer_obj PRIVATE ${OPINFER_SRCS})
  endif()

  file(GLOB OPTILING_SRCS ${SOURCE_DIR}/*_tiling*.cpp)
  if(OPTILING_SRCS)
    add_tiling_modules()
    # 注入 PyPTO codegen 头文件的 include 路径（CMake 3.16 兼容；源文件显式 include）
    pypto_include_tiling_gen()
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE ${OPTILING_SRCS})
  endif()

  file(GLOB AICPU_SRCS ${SOURCE_DIR}/*_aicpu.cpp)
  if(AICPU_SRCS)
    add_aicpu_kernel_modules()
    target_sources(${OPHOST_NAME}_aicpu_obj PRIVATE ${AICPU_SRCS})
  endif()

  if(MODULE_OPTYPE)
    list(LENGTH MODULE_OPTYPE OpTypeLen)
    list(LENGTH MODULE_ACLNNTYPE AclnnTypeLen)
    if(NOT ${OpTypeLen} EQUAL ${AclnnTypeLen})
      message(FATAL_ERROR "OPTYPE AND ACLNNTYPE Should be One-to-One")
    endif()
    math(EXPR index "${OpTypeLen} - 1")
    foreach(i RANGE ${index})
      list(GET MODULE_OPTYPE ${i} OpType)
      list(GET MODULE_ACLNNTYPE ${i} AclnnType)
      if(${AclnnType} STREQUAL "aclnn"
         OR ${AclnnType} STREQUAL "aclnn_inner"
         OR ${AclnnType} STREQUAL "aclnn_exclude"
        )
        file(GLOB OPDEF_SRCS ${SOURCE_DIR}/${OpType}_def*.cpp)
        if(OPDEF_SRCS)
          target_sources(${OPHOST_NAME}_opdef_${AclnnType}_obj INTERFACE ${OPDEF_SRCS})
        endif()
      else()
        message(FATAL_ERROR "ACLNN TYPE UNSUPPORTED, ONLY SUPPORT aclnn/aclnn_inner/aclnn_exclude")
      endif()
    endforeach()
  else()
    file(GLOB OPDEF_SRCS ${SOURCE_DIR}/*_def*.cpp)
    if(OPDEF_SRCS)
      message(
        FATAL_ERROR
          "Should Manually specify aclnn/aclnn_inner/aclnn_exclude\n"
          "usage: add_modules_sources(OPTYPE optypes ACLNNTYPE aclnntypes)\n"
          "example: add_modules_sources(OPTYPE add ACLNNTYPE aclnn_exclude)"
        )
    endif()
  endif()
endmacro()

function(add_dependent_ops dependent_ops)
  foreach(dep_op ${dependent_ops})
    # 查询依赖算子所在目录
    file(GLOB
      dep_op_path_list
      "${CMAKE_CURRENT_SOURCE_DIR}/../../image/${dep_op}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../../objdetect/${dep_op}"
    )
    # 检查依赖存在
    if(NOT dep_op_path_list)
      message(FATAL_ERROR "dependent operator(${dep_op}) not exists")
    endif()
    list(LENGTH ${dep_op_path_list} find_dep_ops_count)
    if(find_dep_ops_count GREATER 1)
      message(FATAL_ERROR "dependent operator(${dep_op}) is not unique, the found operators:${dep_op_path_list}")
    endif()

    # 不在编译列表则加入，ASCEND_OP_NAME 为空表示全部编译，则不单独编译
    if(ASCEND_OP_NAME AND (NOT (dep_op IN_LIST ASCEND_OP_NAME)))
      # 加入依赖并去重
      set(NEW_OP_NAMES ${ASCEND_OP_NAME} ${dep_op})
      list(REMOVE_DUPLICATES NEW_OP_NAMES)
      set(ASCEND_OP_NAME
          ${NEW_OP_NAMES}
          CACHE STRING "Ascend op names to compile" FORCE
        )
      # 添加目录
      get_filename_component(dep_op_path "${dep_op_path_list}" ABSOLUTE)
      get_filename_component(dep_op_parent "${dep_op_path}" DIRECTORY)
      get_filename_component(parent_path "${dep_op_parent}" NAME)
      message(STATUS "add dependent operator: ${parent_path}/${dep_op}, path: ${dep_op_path}")
      add_subdirectory("${dep_op_path}" "${CMAKE_BINARY_DIR}/dependent-ops/${parent_path}/${dep_op}")
    endif()
  endforeach()
endfunction()

# 从两个长度一致的列表中查找相同位置的元素
function(find_value_by_key key_list value_list search_key result)
  list(LENGTH key_list key_list_length)
  list(LENGTH value_list value_list_length)
  if(NOT ${key_list_length} EQUAL ${value_list_length})
    message(FATAL_ERROR "key_list length is ${key_list_length}, value_list length is ${value_list_length}, not equal")
  endif()
  set(found_value "")
  if(key_list_length GREATER 0)
    list(FIND key_list ${search_key} index)
    if(NOT ${index} EQUAL -1)
      list(GET value_list ${index} found_value)
    endif()
  endif()
  set(${result} ${found_value} PARENT_SCOPE)
endfunction()

# 收集所有匹配 key 的 value，保持配对顺序，支持同一芯片型号配置多个 tiling 目录；结果去重，
# 避免 arch 归一化后同 arch 的多条目（如 ascend950 与 ascend350 同为 dav_3510）联合命中产生重复目录；
# 去重用 list(FIND) 实现而非 if(... IN_LIST ...)，避免引入 CMP0057 策略依赖，
# 保证本文件可被脚本模式（如 query.cmake）直接 include
function(find_values_by_key key_list value_list search_key result)
  list(LENGTH key_list key_list_length)
  list(LENGTH value_list value_list_length)
  if(NOT ${key_list_length} EQUAL ${value_list_length})
    message(FATAL_ERROR "key_list length is ${key_list_length}, value_list length is ${value_list_length}, not equal")
  endif()
  set(found_values "")
  set(index 0)
  while(index LESS key_list_length)
    list(GET key_list ${index} key)
    if("${key}" STREQUAL "${search_key}")
      list(GET value_list ${index} value)
      list(FIND found_values "${value}" _dup_index)
      if(NOT "${value}" STREQUAL "" AND _dup_index EQUAL -1)
        list(APPEND found_values ${value})
      endif()
    endif()
    math(EXPR index "${index} + 1")
  endwhile()
  set(${result} "${found_values}" PARENT_SCOPE)
endfunction()

###################################################################################################
# get npuArch by socVersion, mapping is consistent with get_simulator_chip_version in scripts/build_example.sh
# 映射列表 ASCEND_ALL_COMPUTE_UNIT/SOC_TO_ARCH_VALUES 定义在 soc_arch_variables.cmake，两者按位置一一对应
# usage: get_npu_arch_by_soc_version(<soc_version> <out_var>)
# e.g.: get_npu_arch_by_soc_version("ascend910b" npu_arch) -> npu_arch is dav_2201
# 未匹配的 socVersion（如 ascend610lite/ascend630 等暂无 npuArch 的 soc）返回空串
###################################################################################################
function(get_npu_arch_by_soc_version soc_version npu_arch)
    string(TOLOWER "${soc_version}" soc_version_lower)
    list(FIND ASCEND_ALL_COMPUTE_UNIT ${soc_version_lower} index)
    if(NOT index EQUAL -1)
        list(GET SOC_TO_ARCH_VALUES ${index} mapped_value)
        set(${npu_arch} ${mapped_value} PARENT_SCOPE)
    else()
        set(${npu_arch} "" PARENT_SCOPE)
    endif()
endfunction()

function(get_soc_version_by_npu_arch npu_arch soc_version)
    list(LENGTH SOC_TO_ARCH_VALUES arch_list_length)
    set(mapped_list)
    set(index 0)
    # SOC_TO_ARCH_VALUES 含空占位元素（foreach 展开会丢弃空元素），须用 list(GET) 按位遍历
    while(index LESS arch_list_length)
        list(GET SOC_TO_ARCH_VALUES ${index} arch)
        if("${npu_arch}" STREQUAL "${arch}")
            list(GET ASCEND_ALL_COMPUTE_UNIT ${index} mapped_value)
            list(APPEND mapped_list ${mapped_value})
        endif()
        math(EXPR index "${index} + 1")
    endwhile()
    if(mapped_list)
        set(${soc_version} ${mapped_list} PARENT_SCOPE)
    else()
        set(${soc_version} "" PARENT_SCOPE)
    endif()
endfunction()

# ------------------------------------------------------------------------------------------------------------
# require_pypto_pro(<op_name>)
#   Require pypto_pro for the current operator. Call at the beginning of an operator's CMakeLists.txt, before
#   registering any host or kernel build rules. If pypto_pro is unavailable in ASCEND_PYTHON_EXECUTABLE, warn
#   and return from the caller's CMakeLists.txt so the whole operator is skipped.
# ------------------------------------------------------------------------------------------------------------
macro(require_pypto_pro op_name)
  get_property(_pypto_pro_checked GLOBAL PROPERTY PYPTO_PRO_CHECKED)
  if(NOT _pypto_pro_checked)
    execute_process(
      COMMAND ${ASCEND_PYTHON_EXECUTABLE} -c
              "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pypto_pro') else 1)"
      RESULT_VARIABLE _pypto_pro_check_result
      OUTPUT_QUIET
      ERROR_QUIET
      )
    if(_pypto_pro_check_result EQUAL 0)
      set_property(GLOBAL PROPERTY PYPTO_PRO_AVAILABLE TRUE)
    else()
      set_property(GLOBAL PROPERTY PYPTO_PRO_AVAILABLE FALSE)
    endif()
    set_property(GLOBAL PROPERTY PYPTO_PRO_CHECKED TRUE)
  endif()

  get_property(_pypto_pro_available GLOBAL PROPERTY PYPTO_PRO_AVAILABLE)
  if(NOT _pypto_pro_available)
    message(WARNING "pypto_pro is unavailable in ${ASCEND_PYTHON_EXECUTABLE}; skip operator ${op_name}.")
    return()
  endif()

  unset(_pypto_pro_checked)
  unset(_pypto_pro_check_result)
  unset(_pypto_pro_available)
endmacro()

# ------------------------------------------------------------------------------------------------------------
# enable_pypto_kernel(<op_file>)
#   Mark an operator whose kernel is written in PyPTO. Call ONCE from the op's CMakeLists.txt, and BEFORE
#   add_all_modules_sources(...) / add_modules_sources(...) (so the tiling logic can read PYPTO_GEN_DIR).
#   Works from both ops-cv call sites: the op root CMakeLists.txt (op_kernel/<op_file>.py) and an
#   op_host/CMakeLists.txt (../op_kernel/<op_file>.py).
#   It runs pypto codegen at configure time into a pypto-exclusive dir, exposes PYPTO_GEN_DIR to the caller
#   scope (for the host tiling force-include), and records cache flags consumed by kernel_src_copy /
#   prepare_compile_from_config to install the generated artifacts into the kernel staging dirs.
# ------------------------------------------------------------------------------------------------------------
function(enable_pypto_kernel op_file)
  set(_compute_units ${ASCEND_COMPUTE_UNIT})
  list(FILTER _compute_units INCLUDE REGEX ".+")
  if(NOT _compute_units)
    message(FATAL_ERROR "enable_pypto_kernel: ASCEND_COMPUTE_UNIT is empty")
  endif()
  list(GET _compute_units 0 _soc_unit)

  # ops-cv has two op layouts: add_all_modules_sources() from the op root, and add_modules_sources() from
  # op_host/. Accept both so enable_pypto_kernel() sits next to whichever one the operator uses.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/${op_file}.py")
    set(_op_dir "${CMAKE_CURRENT_SOURCE_DIR}")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/${op_file}.py")
    get_filename_component(_op_dir "${CMAKE_CURRENT_SOURCE_DIR}/.." REALPATH)
  else()
    message(FATAL_ERROR "enable_pypto_kernel: kernel python file not found: "
                        "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/${op_file}.py")
  endif()
  set(_py "${_op_dir}/op_kernel/${op_file}.py")
  get_filename_component(_op_name "${_op_dir}" NAME)

  # Same op selection as add_modules_sources / add_all_modules_sources: an empty ASCEND_OP_NAME means
  # build everything. Bail out before the codegen for an op this build did not ask for, so an unrelated
  # --ops=... build neither pays for the codegen nor picks up --pypto-ops / PYPTOPRO_JIT_ARCH.
  list(FIND ASCEND_OP_NAME ${_op_name} _op_index)
  if(NOT "${ASCEND_OP_NAME}" STREQUAL "" AND _op_index EQUAL -1)
    return()
  endif()

  set(_gen "${CMAKE_BINARY_DIR}/binary/${_soc_unit}/${op_file}_pypto_gen")

  message(STATUS "pypto codegen: ${op_file} -> ${_gen}")
  execute_process(
    COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${OPS_CV_DIR}/scripts/util/pypto_codegen.py
            --py-file "${_py}" --out-dir "${_gen}"
            --op-file "${op_file}" --soc "${_soc_unit}"
    RESULT_VARIABLE _rc
    )
  if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "pypto codegen failed for ${op_file} (exit ${_rc})")
  endif()

  # Re-run configure (hence codegen) when the kernel python source changes.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_py})

  # Read by add_tiling_sources / add_modules_sources (they run in this caller scope) to force-include the
  # generated tiling headers into this op's tiling cpp.
  set(PYPTO_GEN_DIR ${_gen} PARENT_SCOPE)
  # Read by kernel_src_copy and prepare_compile_from_config (separate scopes), keyed by the op dir name so
  # they can stage the generated artifacts next to the copied op_kernel sources.
  set(_gen_dirs ${${_op_name}_pypto_gen_dirs})
  list(APPEND _gen_dirs ${_gen})
  list(REMOVE_DUPLICATES _gen_dirs)
  set(${_op_name}_pypto_gen_dirs "${_gen_dirs}" CACHE INTERNAL "pypto gen dirs for op ${_op_name}")
  # Collected by add_ops_impl_target and passed to ascendc_impl_build.py as --pypto-ops so those ops get the
  # pypto wrapper variant (it calls pypto_compile_op on the DSL .py). Keyed by op_file (matches
  # op_desc.op_file).
  set_property(GLOBAL APPEND PROPERTY PYPTO_ENABLED_OPS ${op_file})
endfunction()

# ------------------------------------------------------------------------------------------------------------
# pypto_soc_to_arch(<soc> <out_var>)
#   Map an ASCEND_COMPUTE_UNIT to the pypto codegen arch token, mirroring _ARCH_MAP in
#   scripts/util/pypto_codegen.py. Sets <out_var> to the empty string for an unmapped soc, which leaves
#   pypto on its own default. pypto-pro only supports dav-3510 ("3510").
# ------------------------------------------------------------------------------------------------------------
function(pypto_soc_to_arch soc out_var)
  string(TOLOWER "${soc}" _soc)
  if(_soc STREQUAL "ascend950")
    set(${out_var} "3510" PARENT_SCOPE)
  else()
    set(${out_var} "" PARENT_SCOPE)
  endif()
endfunction()

# ------------------------------------------------------------------------------------------------------------
# pypto_jit_arch_env(<soc> <out_var>)
#   Build the `export PYPTOPRO_JIT_ARCH=<arch> &&` prefix for the kernel-compile commands of ops marked by
#   enable_pypto_kernel. pypto_compile_op() reads PYPTOPRO_JIT_ARCH in the opc process and otherwise defaults
#   to dav-3510, which emits instructions the other socs cannot assemble. Sets <out_var> to the empty string when
#   no pypto op is being built or the soc has no mapping (non-pypto ops never read the variable).
# ------------------------------------------------------------------------------------------------------------
function(pypto_jit_arch_env soc out_var)
  set(${out_var} "" PARENT_SCOPE)
  get_property(_pypto_ops GLOBAL PROPERTY PYPTO_ENABLED_OPS)
  if(NOT _pypto_ops)
    return()
  endif()
  pypto_soc_to_arch("${soc}" _arch)
  if(NOT _arch)
    message(WARNING "pypto: no arch mapping for soc '${soc}'; leaving PYPTOPRO_JIT_ARCH unset.")
    return()
  endif()
  set(${out_var} export PYPTOPRO_JIT_ARCH=${_arch} && PARENT_SCOPE)
endfunction()

# ------------------------------------------------------------------------------------------------------------
# pypto_include_tiling_gen()
#   将 PyPTO codegen 目录(PYPTO_GEN_DIR)以 target_include_directories 的方式注入
#   tiling 目标的 include 路径。目标级 include 跨目录安全（CMake targets 全局可见），
#   仅要求 CMake 3.16；tiling 源文件需显式 include 生成的 *_tilingkey.h / *_tiling.h。
#   替代旧方案（set_source_files_properties + TARGET_DIRECTORY，需 CMake >= 3.18）。
# ------------------------------------------------------------------------------------------------------------
function(pypto_include_tiling_gen)
  if(NOT DEFINED PYPTO_GEN_DIR)
    return()
  endif()
  if(NOT TARGET ${OPHOST_NAME}_tiling_obj)
    return()
  endif()
  target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${PYPTO_GEN_DIR})
endfunction()

function(add_tiling_sources tiling_dir disable_in_opp)
  if(NOT disable_in_opp)
    set(disable_in_opp FALSE)
  endif()
  if(NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG AND disable_in_opp)
    message(STATUS "don't need add tiling sources")
    return()
  endif()

  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
  set(_tiling_globs ${SOURCE_DIR}/op_host/*_tiling*.cpp)
  foreach(_tiling_sub_dir IN LISTS tiling_dir)
    if(NOT "${_tiling_sub_dir}" STREQUAL "")
      list(APPEND _tiling_globs ${SOURCE_DIR}/op_host/${_tiling_sub_dir}/*_tiling*.cpp)
    endif()
  endforeach()
  file(GLOB OPTILING_SRCS ${_tiling_globs})

  if(OPTILING_SRCS)
    add_tiling_modules()
    # 注入 PyPTO codegen 头文件的 include 路径（CMake 3.16 兼容；源文件显式 include）
    pypto_include_tiling_gen()
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE ${OPTILING_SRCS})
  endif()
endfunction()

# usage: add_all_modules_sources(OPTYPE ACLNNTYPE DEPENDENCIES COMPUTE_UNIT TILING_DIR DISABLE_IN_OPP HOSTCPU)
# ACLNNTYPE 支持类型aclnn/aclnn_inner/aclnn_exclude
# OPTYPE 和 ACLNNTYPE 需一一对应
# DEPENDENCIES 指定依赖的算子名称列表
# COMPUTE_UNIT 支持的芯片，支持soc版本（ascend950等）与npuArch版本（dav_3510等）混配，必须与TILING_DIR
#             按位置一一对应；函数内逐项将soc转换为npuArch后统一按arch匹配（同arch的soc共享tiling目录，
#             如ascend950与ascend350同为dav_3510）；缺省为配置所有的soc
# TILING_DIR 设置所支持芯片类型对应的tiling文件目录，必须与COMPUTE_UNIT一一对应，示例：arch22 arch35
#            同一arch可在 COMPUTE_UNIT 中重复填写，并按位置配对多个目录，
#            示例：COMPUTE_UNIT dav_2201 dav_2201 dav_3510 TILING_DIR arch22 arch22_common arch35
# DISABLE_IN_OPP 设置是否在opp包中编译tiling文件，布尔类型：TRUE，FALSE
# HOSTCPU 设置是否编译host侧常量折叠OBJECT，布尔类型：TRUE，FALSE，仅在built-in包生效
macro(add_all_modules_sources)
  set(options AUTO_UT)
  set(oneValueArgs DISABLE_IN_OPP HOSTCPU)
  set(multiValueArgs OPTYPE ACLNNTYPE DEPENDENCIES COMPUTE_UNIT TILING_DIR)

  cmake_parse_arguments(MODULE "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
  # NPU_ARCH 参数已合并进 COMPUTE_UNIT（支持 soc/npuArch 混配）：误传旧参数或其他未知参数时
  # 显式报错，避免被静默忽略后按缺省 COMPUTE_UNIT 处理或触发与根因无关的 key/value 长度报错
  if(MODULE_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR
            "add_all_modules_sources: unparsed arguments ${MODULE_UNPARSED_ARGUMENTS}; "
            "NPU_ARCH has been merged into COMPUTE_UNIT, which now accepts mixed soc/npuArch entries")
  endif()
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  add_opbase_modules()
  # opapi l0 默认全部编译
  file(GLOB OPAPI_L0_SRCS ${SOURCE_DIR}/op_api/*.cpp)
  list(FILTER OPAPI_L0_SRCS EXCLUDE REGEX "aclnn_")
  if(OPAPI_L0_SRCS)
    add_opapi_modules()
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${OPAPI_L0_SRCS})
  endif()

  # 获取算子层级目录名称，判断是否编译该算子
  get_filename_component(OP_NAME ${SOURCE_DIR} NAME)
  list(FIND ASCEND_OP_NAME ${OP_NAME} INDEX)
  if(NOT "${ASCEND_OP_NAME}" STREQUAL "" AND INDEX EQUAL -1)
    # ASCEND_OP_NAME 为空表示全部编译
    return()
  endif()

  if(OP_NAME IN_LIST COMPILED_OPS)
    # 已经编译过，忽略
    message(STATUS "already compiled ${OP_NAME}, skip")
    return()
  endif()
  # 记录全局的COMPILED_OPS和COMPILED_OP_DIRS，其中COMPILED_OP_DIRS只记录到算子名，例如image/resize_bilinear_v2
  set(COMPILED_OPS
      ${COMPILED_OPS} ${OP_NAME}
      CACHE STRING "Compiled Ops" FORCE
    )
  set(COMPILED_OP_DIRS
      ${COMPILED_OP_DIRS} ${SOURCE_DIR}
      CACHE STRING "Compiled Ops Dirs" FORCE
    )

  # 添加依赖算子
  add_dependent_ops("${MODULE_DEPENDENCIES}")

  file(GLOB OPAPI_HEADERS ${SOURCE_DIR}/op_api/aclnn_*.h)
  if(OPAPI_HEADERS)
    target_sources(${OPHOST_NAME}_aclnn_exclude_headers INTERFACE ${OPAPI_HEADERS})
  endif()
  file(GLOB OPAPI_L2_SRCS ${SOURCE_DIR}/op_api/aclnn_*.cpp)
  if(OPAPI_L2_SRCS)
    add_opapi_modules()
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${OPAPI_L2_SRCS})
  endif()

  file(GLOB OPINFER_SRCS ${SOURCE_DIR}/op_host/*_infershape*.cpp)
  if(OPINFER_SRCS)
    add_infer_modules()
    target_sources(${OPHOST_NAME}_infer_obj PRIVATE ${OPINFER_SRCS})
  endif()

  # 添加tiling文件：仅 COMPUTE_UNIT 参数，支持 soc（ascend950 等）与 npuArch（dav_3510 等）混配，
  # 与 TILING_DIR 按位置一一配对；逐项将 soc 转换为 npuArch（npuArch 条目原样保留小写）后统一按 arch
  # 匹配；当前构建芯片同样转换为 npuArch 后参与匹配。arch 化后同 arch 的 soc 共享 tiling 目录
  # （如 ascend950 与 ascend350 同为 dav_3510，可命中全部配对目录）；
  # 声明侧与构建侧对称处理无 npuArch 映射的条目/芯片：均回退小写 soc 名参与匹配，
  # 保持与旧 COMPUTE_UNIT 按 soc 名命中的行为一致；两侧均未命中时回退默认 tiling 目录；
  # ASCEND_COMPUTE_UNIT 为多 SoC 列表时（打包/集成配置会传入列表）不参与匹配，
  # 与基线行为一致回退默认 tiling 目录，同时避免整列表传入单 SoC 映射函数导致 configure 中止
  set(tiling_dir "")
  set(_cur_keys "")
  foreach(_unit IN LISTS MODULE_COMPUTE_UNIT)
    get_npu_arch_by_soc_version("${_unit}" _unit_arch)
    if(_unit_arch)
      list(APPEND _cur_keys "${_unit_arch}")
    else()
      string(TOLOWER "${_unit}" _unit_lower)
      list(APPEND _cur_keys "${_unit_lower}")
    endif()
  endforeach()
  set(_cur_key "")
  list(LENGTH ASCEND_COMPUTE_UNIT _build_cu_len)
  if(NOT _build_cu_len GREATER 1)
    get_npu_arch_by_soc_version("${ASCEND_COMPUTE_UNIT}" _cur_key)
    if(NOT _cur_key)
      string(TOLOWER "${ASCEND_COMPUTE_UNIT}" _cur_key)
    endif()
  endif()
  if(_cur_key)
    find_values_by_key("${_cur_keys}" "${MODULE_TILING_DIR}" "${_cur_key}" tiling_dir)
  endif()
  add_tiling_sources("${tiling_dir}" "${MODULE_DISABLE_IN_OPP}")

  # Some existing TF plugin sources in ops-cv still depend on non-public GE headers
  # and cannot be built with the installed CANN package yet. Keep automatic
  # collection disabled by default and use add_tf_plugin_sources() for explicit
  # verification until those files are adapted.
  if(ENABLE_AUTO_TF_PLUGIN_SOURCES AND BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG AND NOT ENABLE_TEST)
    file(GLOB TF_PLUGIN_SRCS ${SOURCE_DIR}/framework/*_tf_plugin.cpp)
    if(TF_PLUGIN_SRCS)
      target_sources(${TF_PLUGIN_NAME}_obj PRIVATE ${TF_PLUGIN_SRCS})
    endif()
  endif()

  if(NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
    file(GLOB AICPU_SRCS ${SOURCE_DIR}/op_kernel_aicpu/*_aicpu*.cpp)
    if(AICPU_SRCS)
      add_aicpu_kernel_modules()
      target_sources(${OPHOST_NAME}_aicpu_obj PRIVATE ${AICPU_SRCS})
    endif()
  endif()

  # Host-side constant folding: compile aicpu source as x86 OBJECT for libopconstant_folding_cv.so
  # Only enabled when HOSTCPU TRUE is passed to add_all_modules_sources
  if(MODULE_HOSTCPU AND BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG AND NOT ENABLE_CUSTOM)
    file(GLOB AICPU_HOST_SRCS ${SOURCE_DIR}/op_kernel_aicpu/*_aicpu.cpp)
    if(AICPU_HOST_SRCS AND NOT DISABLE_AICPU)
      set(HOST_OBJ_NAME ${OP_NAME}_host_const_obj)
      add_aicpu_host_kernel_modules(${HOST_OBJ_NAME})
      target_sources(${HOST_OBJ_NAME} PRIVATE ${AICPU_HOST_SRCS})
    endif()
  endif()

  if(MODULE_OPTYPE)
    list(LENGTH MODULE_OPTYPE OpTypeLen)
    list(LENGTH MODULE_ACLNNTYPE AclnnTypeLen)
    if(NOT ${OpTypeLen} EQUAL ${AclnnTypeLen})
      message(FATAL_ERROR "OPTYPE AND ACLNNTYPE Should be One-to-One (cv op: ${OP_NAME})")
    endif()

    math(EXPR index "${OpTypeLen} - 1")
    foreach(i RANGE ${index})
      list(GET MODULE_OPTYPE ${i} OpType)
      list(GET MODULE_ACLNNTYPE ${i} AclnnType)

      if(${AclnnType} STREQUAL "aclnn"
         OR ${AclnnType} STREQUAL "aclnn_inner"
         OR ${AclnnType} STREQUAL "aclnn_exclude"
        )
        file(GLOB OPDEF_SRCS ${SOURCE_DIR}/op_host/${OpType}_def*.cpp)
        if(OPDEF_SRCS)
          target_sources(${OPHOST_NAME}_opdef_${AclnnType}_obj INTERFACE ${OPDEF_SRCS})
        endif()
      else()
        message(FATAL_ERROR "ACLNN TYPE UNSUPPORTED (cv op: ${OP_NAME})! Only support aclnn/aclnn_inner/aclnn_exclude")
      endif()
    endforeach()
  else()
    file(GLOB OPDEF_SRCS ${SOURCE_DIR}/op_host/*_def*.cpp)
    if(OPDEF_SRCS)
      message(
        FATAL_ERROR
          "cv op ${OP_NAME}: Should Manually specify aclnn/aclnn_inner/aclnn_exclude\n"
          "usage: add_all_modules_sources(OPTYPE [op1 op2] ACLNNTYPE [type1 type2])\n"
          "example: add_all_modules_sources(OPTYPE resize_bilinear_v2 ACLNNTYPE aclnn_exclude)"
        )
    endif()
  endif()

  # 带 op_dsl/<op>.py 的算子接入 CANNBot DSL 编译链路（Native Host / ACLNN Host / 设备 kernel）
  if(EXISTS "${SOURCE_DIR}/op_dsl/${OP_NAME}.py"
     OR (EXISTS "${SOURCE_DIR}/op_dsl/arch35/${OP_NAME}.py"
         AND EXISTS "${SOURCE_DIR}/op_dsl/arch92/${OP_NAME}.py"))
    enable_cannbotdsl_kernel(${OP_NAME} "${SOURCE_DIR}/op_dsl" "${MODULE_ACLNNTYPE}")
  endif()

  file(GLOB OP_GRAPH_SRCS ${SOURCE_DIR}/op_graph/*_graph_*.cpp ${SOURCE_DIR}/op_graph/*_fallback.cpp ${SOURCE_DIR}/op_graph/fusion_pass/*_pass.cpp)
  if(OP_GRAPH_SRCS)
    add_op_graph_modules()
    target_sources(${OP_GRAPH_NAME}_obj PRIVATE ${OP_GRAPH_SRCS})
  endif()

  file(GLOB OP_GRAPH_PROTO_HEADERS ${SOURCE_DIR}/op_graph/*_proto*.h)
  if(OP_GRAPH_PROTO_HEADERS)
    target_sources(${OP_GRAPH_NAME}_proto_headers INTERFACE ${OP_GRAPH_PROTO_HEADERS})
  endif()

  # Opt in after removing the operator's legacy Host and ACLNN UT registration.
  if(MODULE_AUTO_UT AND (UT_TEST_ALL OR OP_HOST_UT OR OP_API_UT))
    add_all_ut_sources(OP_NAME "${OP_NAME}" TILING_DIR ${tiling_dir})
  endif()
endmacro()


# usage: add_op_graph_sources()
macro(add_op_graph_sources)
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  # 获取算子层级目录名称，判断是否编译该算子
  get_filename_component(PARENT_DIR ${SOURCE_DIR} DIRECTORY)
  get_filename_component(OP_NAME ${PARENT_DIR} NAME)
  if(DEFINED ASCEND_OP_NAME
     AND NOT "${ASCEND_OP_NAME}" STREQUAL ""
    )
    if(NOT ${OP_NAME} IN_LIST ASCEND_OP_NAME)
      return()
    endif()
  endif()

  if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
    file(GLOB OP_GRAPH_SRCS ${SOURCE_DIR}/*_graph*.cpp ${SOURCE_DIR}/fusion_pass/*_pass.cpp)
  else()
    file(GLOB OP_GRAPH_SRCS ${SOURCE_DIR}/*_graph*.cpp)
  endif()
  if(OP_GRAPH_SRCS)
    add_op_graph_modules()
    target_sources(${OP_GRAPH_NAME}_obj PRIVATE ${OP_GRAPH_SRCS})
  endif()

  file(GLOB OP_GRAPH_PROTO_HEADERS ${SOURCE_DIR}/*_proto*.h)
  if(OP_GRAPH_PROTO_HEADERS)
    target_sources(${OP_GRAPH_NAME}_proto_headers INTERFACE ${OP_GRAPH_PROTO_HEADERS})
  endif()
endmacro()

# ######################################################################################################################
# get operating system info
# ######################################################################################################################
function(get_system_info SYSTEM_INFO)
  if(UNIX)
    execute_process(
      COMMAND
        grep -i ^id= /etc/os-release
      OUTPUT_VARIABLE TEMP
      )
    string(REGEX REPLACE "\n|id=|ID=|\"" "" SYSTEM_NAME ${TEMP})
    set(${SYSTEM_INFO}
        ${SYSTEM_NAME}_${CMAKE_SYSTEM_PROCESSOR}
        PARENT_SCOPE
      )
  elseif(WIN32)
    message(STATUS "System is Windows. Only for pre-build.")
  else()
    message(FATAL_ERROR "${CMAKE_SYSTEM_NAME} not support.")
  endif()
endfunction()

# Resolve the registered type, optionally restricting the search to one operator directory.
function(get_op_type_from_op_name OP_NAME OUT_VAR)
  set(op_dir "${CMAKE_CURRENT_SOURCE_DIR}")
  if(ARGC GREATER 2)
    set(op_dir "${ARGV2}")
  endif()
  execute_process(
    COMMAND find "${op_dir}" -name "${OP_NAME}_def.cpp" -exec grep OP_ADD {} \;
    OUTPUT_VARIABLE registration
    OUTPUT_STRIP_TRAILING_WHITESPACE
    )
  string(REGEX MATCH "OP_ADD\\([ \t]*([A-Za-z_][A-Za-z_0-9]*)[ \t]*\\)" registration "${registration}")
  set(${OUT_VAR} "${CMAKE_MATCH_1}" PARENT_SCOPE)
endfunction()

# add_kernel_sources 检测状态按 configure pass 生命周期管理：
# 用 CACHE INTERNAL 跨函数边界传播（PARENT_SCOPE 在包装函数调用链下会随中间作用域销毁，
# 使 SoC/Arch 混用与重复注册检查静默失效），但 CMakeCache 跨 configure pass 持久，
# 多 pass 构建（如 gen_esb 触发的重新 configure）会把上一 pass 的注册误判为重复，
# 故在每次 configure 开始（本文件被 include 时，早于任何算子目录处理）清空上一 pass 残留。
foreach(_aks_stale IN LISTS _aks_state_vars)
  unset(${_aks_stale} CACHE)
endforeach()
unset(_aks_state_vars CACHE)

# Call from the operator directory or its op_kernel subdirectory.
# KERNEL_SRC is relative to op_kernel and defaults to <op_name>.cpp.
# Defaults: all SoCs, simplified key 0, auto-sync enabled, high_performance,optional.
function(add_kernel_sources)
  cmake_parse_arguments(MODULE "" "KERNEL_SRC;SIMPLIFIED_KEY;AUTO_SYNC;IMPL_MODE" "COMPUTE_UNITS;OPTIONS" ${ARGN})
  set(op_dir "${CMAKE_CURRENT_SOURCE_DIR}")
  get_filename_component(op_name "${op_dir}" NAME)
  if(op_name STREQUAL "op_kernel")
    get_filename_component(op_dir "${op_dir}" DIRECTORY)
    get_filename_component(op_name "${op_dir}" NAME)
  endif()
  if(ASCEND_OP_NAME AND NOT op_name IN_LIST ASCEND_OP_NAME)
    return()
  endif()
  get_op_type_from_op_name("${op_name}" op_type "${op_dir}")
  if(NOT op_type)
    message(FATAL_ERROR "add_kernel_sources: cannot find OP_ADD for ${op_name} in ${op_dir}")
  endif()

  set(kernel_src "${op_name}")
  if(MODULE_KERNEL_SRC)
    string(REGEX REPLACE "\\.cpp$" "" kernel_src "${MODULE_KERNEL_SRC}")
  endif()
  get_filename_component(kernel_src_path "${kernel_src}" ABSOLUTE BASE_DIR "${op_dir}/op_kernel")

  set(simplified_key "${MODULE_SIMPLIFIED_KEY}")
  if(NOT simplified_key)
    set(simplified_key "0")
  endif()
  string(TOLOWER "${simplified_key}" simplified_key_lower)
  if(simplified_key_lower STREQUAL "none")
    set(simplified_key "None")
  endif()
  set(impl_mode "${MODULE_IMPL_MODE}")
  if(NOT impl_mode)
    set(impl_mode "high_performance,optional")
  endif()
  string(TOLOWER "${MODULE_AUTO_SYNC}" auto_sync)
  string(JOIN "," unit_options ${MODULE_OPTIONS})

  set(explicit_arches)
  set(explicit_socs)
  set(declarations "${_aks_decl_${op_name}}")
  foreach(unit IN LISTS MODULE_COMPUTE_UNITS)
    string(TOLOWER "${unit}" unit)
    get_npu_arch_by_soc_version("${unit}" arch)
    if(arch)
      list(APPEND explicit_socs "${unit}")
      set(form "soc:${arch}")
      set(conflict "arch:${arch}")
    else()
      set(arch "${unit}")
      list(APPEND explicit_arches "${arch}")
      set(form "arch:${arch}")
      set(conflict "soc:${arch}")
    endif()
    if(conflict IN_LIST declarations)
      message(FATAL_ERROR "add_kernel_sources: ${op_name} mixes SoC and npuArch declarations for ${arch}")
    endif()
    list(APPEND declarations "${form}")
  endforeach()
  list(REMOVE_DUPLICATES declarations)
  # CACHE INTERNAL 而非 PARENT_SCOPE：调用链出现中间函数时 PARENT_SCOPE 落在中间函数
  # 作用域并随其销毁，SoC/Arch 混用检查静默失效；与同函数内 KERNEL_SRC_LIST 等
  # 列表的持久化机制保持一致（pass 开始时由文件头部的重置逻辑清空）
  list(APPEND _aks_state_vars "_aks_decl_${op_name}")
  list(REMOVE_DUPLICATES _aks_state_vars)
  set(_aks_state_vars "${_aks_state_vars}" CACHE INTERNAL "add_kernel_sources state keys" FORCE)
  set(_aks_decl_${op_name} "${declarations}" CACHE INTERNAL "add_kernel_sources declarations" FORCE)

  set(target_units)
  set(build_units "${ASCEND_COMPUTE_UNIT}")
  list(REMOVE_DUPLICATES build_units)
  foreach(unit IN LISTS build_units)
    get_npu_arch_by_soc_version("${unit}" arch)
    string(TOLOWER "${unit}" lower_unit)
    if(MODULE_COMPUTE_UNITS AND NOT (lower_unit IN_LIST explicit_socs OR arch IN_LIST explicit_arches
                                    OR lower_unit IN_LIST explicit_arches))
      continue()
    endif()
    set(sources_var "_aks_sources_${op_name}_${unit}")
    if(kernel_src_path IN_LIST ${sources_var})
      message(FATAL_ERROR "add_kernel_sources: ${op_name} registers KERNEL_SRC '${kernel_src}' twice for ${unit}")
    endif()
    list(APPEND ${sources_var} "${kernel_src_path}")
    list(APPEND _aks_state_vars "${sources_var}")
    list(REMOVE_DUPLICATES _aks_state_vars)
    set(_aks_state_vars "${_aks_state_vars}" CACHE INTERNAL "add_kernel_sources state keys" FORCE)
    set(${sources_var} "${${sources_var}}" CACHE INTERNAL "add_kernel_sources registered sources" FORCE)
    list(APPEND target_units "${unit}")
  endforeach()
  if(NOT MODULE_COMPUTE_UNITS)
    set(target_units ALL)
  endif()

  foreach(unit IN LISTS target_units)
    if(MODULE_KERNEL_SRC)
      list(APPEND KERNEL_SRC_LIST "${op_type} ${unit} ${kernel_src}")
    endif()
    list(APPEND SIMPLIFIED_KEY_LIST "${op_type} ${unit} ${simplified_key}")
    list(APPEND IMPL_MODE_LIST "${op_type} ${unit} ${impl_mode}")
    if(auto_sync STREQUAL "false")
      list(APPEND AUTO_SYNC_LIST "${op_type} ${unit} false")
    elseif(auto_sync STREQUAL "true")
      # 显式 TRUE 需要落盘以覆盖旧 ascendc_config.json 的 false（缺省不登记，走 legacy 回退）
      list(APPEND AUTO_SYNC_LIST "${op_type} ${unit} true")
    endif()
    if(unit_options)
      list(APPEND OPTION_LIST "${op_type} ${unit} ${unit_options}")
    endif()
  endforeach()
  foreach(config_list KERNEL_SRC_LIST SIMPLIFIED_KEY_LIST IMPL_MODE_LIST AUTO_SYNC_LIST OPTION_LIST)
    set(${config_list} "${${config_list}}" CACHE INTERNAL "Kernel source configuration" FORCE)
  endforeach()
endfunction()

# ######################################################################################################################
# add compile options, e.g.: -g -O0
# ######################################################################################################################
function(add_ops_compile_options OP_TYPE)
  cmake_parse_arguments(OP_COMPILE "" "OP_TYPE" "COMPUTE_UNIT;OPTIONS" ${ARGN})
  execute_process(
    COMMAND
      ${ASCEND_PYTHON_EXECUTABLE} ${OPS_CV_DIR}/scripts/util/ascendc_gen_options.py
      ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS} ${OP_TYPE} ${OP_COMPILE_COMPUTE_UNIT} ${OP_COMPILE_OPTIONS}
    RESULT_VARIABLE EXEC_RESULT
    OUTPUT_VARIABLE EXEC_INFO
    ERROR_VARIABLE EXEC_ERROR
    )
  if(${EXEC_RESULT})
    message("add ops compile options info: ${EXEC_INFO}")
    message("add ops compile options error: ${EXEC_ERROR}")
    message(FATAL_ERROR "add ops compile options failed!")
  endif()
endfunction()

# ######################################################################################################################
# check whether the compiled operators meet expectations
# ######################################################################################################################
function(check_compiled_ops)
  # framework ONNX 插件（common/src/framework）可能没有独立算子实现目录，不走 image/objdetect
  # 的目录扫描，故 COMPILED_OPS 不会含它们；但插件源码与 UT 仍存在，--ops=<插件算子> 应生效。
  # 这里在比对前主动扫描 common/src/framework 的 *_onnx_plugin.cpp，从文件名提取算子名注入。
  # 注意：本函数在 CMakeLists.txt 末尾调用，无论 ENABLE_EXPERIMENTAL 与否都会执行
  # （experimental 模式下 common/src/framework 不被 add_subdirectory，宏注入路径不可达，必须在此注入）。
  file(GLOB _fw_onnx_plugin_srcs ${OPS_CV_DIR}/common/src/framework/*_onnx_plugin.cpp)
  foreach(_plugin_src ${_fw_onnx_plugin_srcs})
    get_filename_component(_plugin_name ${_plugin_src} NAME_WE)
    string(REGEX REPLACE "_onnx_plugin$" "" _op_name "${_plugin_name}")
    if(_op_name AND NOT _op_name IN_LIST COMPILED_OPS)
      set(COMPILED_OPS
          ${COMPILED_OPS} ${_op_name}
          CACHE STRING "Compiled Ops" FORCE)
    endif()
  endforeach()

  message(STATUS "Ops for this compilation contains: ${COMPILED_OPS}")
  if(COMPILED_OPS STREQUAL "")
    message(FATAL_ERROR "Specified ops not found in this depository, please check --ops parameter")
  endif()

  # 未指定算子，全部编译
  if(NOT NEED_COMPILE_OPS)
    return()
  endif()

  # 指定了但未参与编译的算子，即为无效算子名，应该报错
  set(not_compiled_ops)
  foreach(op_name IN LISTS NEED_COMPILE_OPS)
    if(NOT op_name IN_LIST COMPILED_OPS)
      list(APPEND not_compiled_ops ${op_name})
    endif()
  endforeach()

  if(NOT not_compiled_ops)
    return()
  endif()

  list(JOIN not_compiled_ops "," not_compiled_ops_str)
  if(ENABLE_EXPERIMENTAL)
    message(FATAL_ERROR
        "Specified ops(${not_compiled_ops_str}) not found in experimental, please check --ops parameter"
    )
  else()
    message(FATAL_ERROR
        "Specified ops(${not_compiled_ops_str}) not found in this depository, please check --ops parameter"
    )
  endif()
endfunction()

function(protobuf_generate_external comp c_var h_var)
  if (NOT ARGN)
    message(SEND_ERROR "Error: protobuf_generate() called without any proto files")
    return()
  endif()

  set(${c_var})
  set(${h_var})
  set(_add_target FALSE)

  set(extra_option "")
  foreach(arg ${ARGN})
    if ("${arg}" MATCHES "--proto_path")
      set(extra_option ${arg})
    endif()
  endforeach()

  foreach(file ${ARGN})
    if ("${file}" STREQUAL "TARGET")
      set(_add_target TRUE)
      continue()
    endif()

    if ("${file}" MATCHES "--proto_path")
      continue()
    endif()

    get_filename_component(abs_file ${file} ABSOLUTE)
    get_filename_component(file_name ${file} NAME_WE)
    get_filename_component(file_dir ${abs_file} PATH)
    get_filename_component(parent_subdir ${file_dir} NAME)

    if ("${parent_subdir}" STREQUAL "proto")
      set(proto_output_path ${CMAKE_BINARY_DIR}/proto/${comp}/proto)
    else()
      set(proto_output_path ${CMAKE_BINARY_DIR}/proto/${comp}/proto/${parent_subdir})
    endif()
    list(APPEND ${c_var} "${proto_output_path}/${file_name}.pb.cc")
    list(APPEND ${h_var} "${proto_output_path}/${file_name}.pb.h")

    add_custom_command(
      OUTPUT "${proto_output_path}/${file_name}.pb.cc" "${proto_output_path}/${file_name}.pb.h"
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
      COMMAND ${CMAKE_COMMAND} -E make_directory "${proto_output_path}"
      COMMAND ${CMAKE_COMMAND} -E echo "generate proto cpp_out ${comp} by ${abs_file}"
      COMMAND ${Protobuf_PROTOC_EXECUTABLE} -I${file_dir} ${extra_option} --cpp_out=${proto_output_path} ${abs_file}
      DEPENDS ${abs_file} host_protoc
      COMMENT "Running C++ protocol buffer compiler on ${file}" VERBATIM)
  endforeach()

    if (_add_target)
      add_custom_target(
        ${comp} DEPENDS ${${c_var}} ${${h_var}})
    endif()

    set_source_files_properties(${${c_var}} ${${h_var}} PROPERTIES GENERATED TRUE)
    set(${c_var} ${${c_var}} PARENT_SCOPE)
    set(${h_var} ${${h_var}} PARENT_SCOPE)
endfunction()


function(add_onnx_plugin_modules)
  if (NOT TARGET ${ONNX_PLUGIN_NAME}_obj)
    set(ge_onnx_proto_srcs
      ${ASCEND_DIR}/include/proto/ge_onnx.proto)

    protobuf_generate_external(onnx ge_onnx_proto_cc ge_onnx_proto_h ${ge_onnx_proto_srcs})

    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      npu_op_library(${ONNX_PLUGIN_NAME}_obj GRAPH ${ge_onnx_proto_h})
    else()
      add_library(${ONNX_PLUGIN_NAME}_obj OBJECT ${ge_onnx_proto_h})
    endif()
    # 为特定目标设置C++14标准
    set_target_properties(${ONNX_PLUGIN_NAME}_obj PROPERTIES
      CXX_STANDARD 14
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
    )
    target_include_directories(${ONNX_PLUGIN_NAME}_obj
      PRIVATE
      ${OP_PROTO_INCLUDE}
      ${CMAKE_BINARY_DIR}/bin
      ${CMAKE_BINARY_DIR}/proto
      ${ONNX_PLUGIN_COMMON_INCLUDE}
      ${JSON_INCLUDE_DIR}
      ${ABS_INSTALL_DIR}
    )
    target_compile_definitions(${ONNX_PLUGIN_NAME}_obj PRIVATE OPS_UTILS_LOG_SUB_MOD_NAME="ONNX_PLUGIN" LOG_CPP)

    if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
      target_compile_options(
        ${ONNX_PLUGIN_NAME}_obj PRIVATE -Dgoogle=ascend_private -fvisibility=hidden -Wno-shadow -Wno-unused-parameter
      )
    else()
      target_compile_options(
        ${ONNX_PLUGIN_NAME}_obj PRIVATE $<$<NOT:$<BOOL:${ENABLE_TEST}>>:-DDISABLE_COMPILE_V1> -Dgoogle=ascend_private
                                       -fvisibility=hidden -Wno-shadow -Wno-unused-parameter
      )
    endif()

    target_link_libraries(
      ${ONNX_PLUGIN_NAME}_obj
      PRIVATE $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx14,intf_pub_cxx14>>
              $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
              $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
              ascend_protobuf_static
              json
      )
  endif()
endfunction()

macro(add_onnx_plugin_sources)
  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})

  file(GLOB ONNX_PLUGIN_SRCS ${SOURCE_DIR}/*_onnx_plugin.cpp)
  add_onnx_plugin_modules()
  target_sources(${ONNX_PLUGIN_NAME}_obj PRIVATE ${ONNX_PLUGIN_SRCS})
endmacro()

function(add_tf_plugin_modules)
  if(NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG OR ENABLE_TEST)
    return()
  endif()

  if(NOT TARGET ${TF_PLUGIN_NAME}_obj)
    set(tf_proto_srcs
      ${ASCEND_DIR}/include/proto/ge_ir.proto
    )
    protobuf_generate_external(tf tf_proto_cc tf_proto_h ${tf_proto_srcs})
    npu_op_library(${TF_PLUGIN_NAME}_obj GRAPH ${tf_proto_h})
    set_target_properties(${TF_PLUGIN_NAME}_obj PROPERTIES
      CXX_STANDARD 14
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
    )
    target_include_directories(${TF_PLUGIN_NAME}_obj
      PRIVATE
      ${OP_PROTO_INCLUDE}
      ${HOST_PROTOC_SRC}
      ${HOST_PROTOC_PATH}
      ${PROTOBUF_INCLUDE_DIRS}
      ${CMAKE_BINARY_DIR}/proto
      ${TF_PLUGIN_COMMON_INCLUDE}
    )
    target_compile_definitions(${TF_PLUGIN_NAME}_obj PRIVATE OPS_UTILS_LOG_SUB_MOD_NAME="TF_PLUGIN" LOG_CPP)
    target_compile_options(
      ${TF_PLUGIN_NAME}_obj PRIVATE -Dgoogle=ascend_private -fvisibility=hidden -Wno-shadow -Wno-unused-parameter
    )
    target_link_libraries(
      ${TF_PLUGIN_NAME}_obj
      PRIVATE $<BUILD_INTERFACE:intf_pub_cxx14>
              $<BUILD_INTERFACE:dlog_headers>
              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
              $<$<TARGET_EXISTS:opbase_infer_objs>:$<TARGET_OBJECTS:opbase_infer_objs>>
              ascend_protobuf_static
    )
  endif()
endfunction()

function(init_tf_plugin_modules)
  add_tf_plugin_modules()
endfunction()

function(add_tf_plugin_sources)
  if(NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG OR ENABLE_TEST)
    return()
  endif()

  set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
  file(GLOB TF_PLUGIN_SRCS ${SOURCE_DIR}/*_tf_plugin.cpp)
  if(TF_PLUGIN_SRCS)
    target_sources(${TF_PLUGIN_NAME}_obj PRIVATE ${TF_PLUGIN_SRCS})
  endif()
endfunction()


# ====================================================================================================================
# CANNBot DSL（cannbotdsl / opkit）编译接入
#
# 仅当 CANNBOTDSL_COMPUTE_UNIT（默认 ascend950）包含于 ASCEND_COMPUTE_UNIT 时激活，其余芯片行为完全不变。
# 三条编译线：
#   1) Native Host 归档（opkit 生成的 host-layout CMakeLists 产出 PIC .a），whole-archive 链入
#      ophost_cv / cust_opmaster 包装 so，并由 opkit 生成 registry/元数据段（_opkit_native_finalize）；
#   2) ACLNN Host 源码包（@aclnn 导出），由 opbuild.cmake 的 cannbotdsl_add_modules 编进
#      ${OPHOST_NAME}_cannbotdsl_opapi_obj，供算子手写 L0 走 DirectInvoke；
#   3) 设备 kernel，发布到 build/binary/<soc>/bin，与 AscendC kernel 共用同一份 binary_info_config.json。
# 产物根目录：${CMAKE_BINARY_DIR}/cannbot_dsl/<op>/
# ====================================================================================================================

# DSL Host 构建：configure 期跑 --mode layout 发现产物清单，build 期跑 --mode host 实际编译
function(cannbotdsl_schedule_host job output source inputs layout aclnn_type)
  set(options)
  if(aclnn_type)
    list(APPEND options --aclnn-type "${aclnn_type}")
  else()
    list(APPEND options --timing-dir "${timing_dir}")
  endif()
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${env}
    "${ASCEND_PYTHON_EXECUTABLE}" "${builder}" --mode layout --source "${source}" --output "${layout}" ${options}
    RESULT_VARIABLE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "DSL Host layout discovery failed: ${job}")
  endif()
  file(READ "${layout}" plan)
  string(JSON last LENGTH "${plan}" files)
  math(EXPR last "${last} - 1")
  set(outputs)
  foreach(index RANGE ${last})
    string(JSON file GET "${plan}" files ${index})
    list(APPEND outputs "${output}/${file}")
  endforeach()
  set(stamp "${output}.built")
  # jobserver 继承父构建并行度
  add_custom_command(OUTPUT "${stamp}" ${outputs}
    COMMAND ${jobserver_command} "${CMAKE_COMMAND}" -E env ${env}
      "${ASCEND_PYTHON_EXECUTABLE}" "${builder}" ${target_args} ${jobs_args} --mode host --source "${source}"
      --output "${output}" --inputs "${inputs}" --layout "${layout}" ${options}
    COMMAND "${CMAKE_COMMAND}" -E touch "${stamp}"
    DEPENDS ${dependencies} "${builder}" "${inputs}" "${layout}" VERBATIM)
  # 带 ALL，默认构建即可产出（stamp 幂等）
  add_custom_target(${job} ALL DEPENDS "${stamp}" ${outputs})
endfunction()

# DSL 编译入口：由 add_all_modules_sources 在发现 op_dsl/<op>.py 时调用
function(enable_cannbotdsl_kernel op_name source_dir aclnn_type)
  # UT 目标不发布 DSL Host 归档与设备资源
  if(UT_TEST_ALL OR OP_HOST_UT OR OP_API_UT OR OP_KERNEL_UT OR OP_KERNEL_AICPU_UT OR OP_GRAPH_UT)
    return()
  endif()
  # DSL 产物在 gen_ops_info / symbol 阶段收尾，仅 installed CANN 包构建时执行
  if(NOT BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
    return()
  endif()
  get_filename_component(_source_dir "${source_dir}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  if(IS_DIRECTORY "${_source_dir}/arch35" AND IS_DIRECTORY "${_source_dir}/arch92")
    set(_dsl_support_list ascend950 ascend960dt ascend960pr)
    set(_dsl_arch_list arch35 arch92 arch92)
    set(_dsl_target_list dav-3510 dav-9201 dav-9201)
    set(_arch_hits "")
    foreach(_soc ${ASCEND_COMPUTE_UNIT})
      list(FIND _dsl_support_list ${_soc} _idx)
      if(NOT _idx EQUAL -1)
        list(APPEND _arch_hits ${_soc})
        set(_arch_index ${_idx})
      endif()
    endforeach()
    list(LENGTH _arch_hits _arch_hit_count)
    if(_arch_hit_count GREATER 1)
      message(FATAL_ERROR "enable_cannbotdsl_kernel: ${op_name} supports one of ${_dsl_support_list}, got: ${_arch_hits}")
    elseif(_arch_hit_count EQUAL 1)
      list(GET _arch_hits 0 _arch_soc)
      list(GET _dsl_arch_list ${_arch_index} _arch_dir)
      list(GET _dsl_target_list ${_arch_index} _arch_target)
      set(_source_dir "${_source_dir}/${_arch_dir}")
      if(NOT _arch_soc STREQUAL CANNBOTDSL_COMPUTE_UNIT)
        set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_ARCH_COMPUTE_UNITS "${_arch_soc}")
      endif()
      set(CANNBOTDSL_COMPUTE_UNIT "${_arch_soc}")
      set(CANNBOTDSL_TARGET "${_arch_target}")
    else()
      return()
    endif()
  endif()
  if(NOT CANNBOTDSL_COMPUTE_UNIT IN_LIST ASCEND_COMPUTE_UNIT)
    message(STATUS "[INFO] On [${ASCEND_COMPUTE_UNIT}], [${op_name}] is a cannbotdsl operator which is only "
                   "compiled on [${CANNBOTDSL_COMPUTE_UNIT}], skip.")
    return()
  endif()
  if(CMAKE_VERSION VERSION_LESS 3.19)
    # 本链路用到 string(JSON) 与 opkit 生成的 file(CONFIGURE)，均要求 CMake >= 3.19（高于仓声明的 3.16）
    message(WARNING "DSL compilation skipped: ${op_name}: CANNBot DSL operators require CMake >= 3.19, "
            "got ${CMAKE_VERSION}")
    return()
  endif()
  get_property(checked GLOBAL PROPERTY CANNBOTDSL_CHECKED)
  if(NOT checked)
    execute_process(COMMAND "${ASCEND_PYTHON_EXECUTABLE}" -c
      "import cannbotdsl, opkit"
      RESULT_VARIABLE result OUTPUT_QUIET ERROR_QUIET)
    if(result EQUAL 0)
      set_property(GLOBAL PROPERTY CANNBOTDSL_AVAILABLE TRUE)
    else()
      set_property(GLOBAL PROPERTY CANNBOTDSL_AVAILABLE FALSE)
    endif()
    set_property(GLOBAL PROPERTY CANNBOTDSL_CHECKED TRUE)
  endif()
  get_property(available GLOBAL PROPERTY CANNBOTDSL_AVAILABLE)
  if(NOT available)
    message(WARNING "DSL compilation skipped (not compiled): ${op_name}: cannbotdsl or opkit is unavailable in ${ASCEND_PYTHON_EXECUTABLE}")
    return()
  endif()
  set(source "${_source_dir}/${op_name}.py")
  set(builder "${OPS_CV_DIR}/cmake/scripts/build_cannbotdsl.py")
  set(target_args --soc "${CANNBOTDSL_COMPUTE_UNIT}" --target "${CANNBOTDSL_TARGET}")
  set(env "ASCEND_HOME_PATH=${ASCEND_CANN_PACKAGE_PATH}"
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
    "PYTHONPATH=${_source_dir}:$ENV{PYTHONPATH}"
    # opkit 用 CXX/AR 编 Host 归档，两者也是 inputs.json 缓存键的一部分。build.sh 每轮都删
    # CMakeCache.txt，而 CMake 只在“全新缓存”的首次 configure 中把探测到的编译器泄漏进 CXX 环境变量，
    # 于是同一轮构建内 inputs.json 会先带 CXX 后不带、每轮反复抖动，导致 DSL Host 归档白重编。
    # 这里显式固定为 CMake 正在用的 Host 编译器/归档器：取值与 opkit 的默认解析（PATH 上的 c++/ar）
    # 一致，但缓存键稳定
    "CXX=${CMAKE_CXX_COMPILER}" "AR=${CMAKE_AR}")
  set(jobserver_command)
  if(CMAKE_GENERATOR STREQUAL "Unix Makefiles")
    # 以 $(MAKE) 作为 sh 的 $0，继承 jobserver 而不再起一层 submake；
    # dry-run/query/touch 模式下 make 仍会执行递归 recipe，这里显式短路
    set(jobserver_command sh -c
      [=[case "${MAKEFLAGS%% *}" in -*) \;\; *[nqt]*) exit 0\;\; esac\; exec "$@"]=] "OpKit $(MAKE)")
  endif()
  set(jobs_args)
  # 未指定 CANNBOTDSL_JOBS 则走 jobserver
  if(NOT "${CANNBOTDSL_JOBS}" STREQUAL "")
    set(jobs_args --jobs "${CANNBOTDSL_JOBS}")
  endif()
  file(GLOB_RECURSE sources CONFIGURE_DEPENDS "${_source_dir}/*.py")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${sources} "${builder}")
  # lowering 缓存目录，可用环境变量 CANNBOTDSL_CACHE_DIR 覆盖
  set(cache "$ENV{CANNBOTDSL_CACHE_DIR}")
  if("${cache}" STREQUAL "")
    set(cache "${CMAKE_BINARY_DIR}/cannbot_dsl/lowering-cache")
  elseif(NOT cache MATCHES "^~")
    get_filename_component(cache "${cache}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
  endif()
  list(APPEND env "CANNBOTDSL_CACHE_DIR=${cache}")
  set(root "${CMAKE_BINARY_DIR}/cannbot_dsl/${op_name}")
  set(inputs "${root}/inputs.json")
  # inputs.list 登记为重配依赖，inputs.cmake 带 _dsl_native/_dsl_aclnn 导出声明
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${env}
    "${ASCEND_PYTHON_EXECUTABLE}" "${builder}" ${target_args} --mode inputs --source "${source}" --output "${inputs}"
    RESULT_VARIABLE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "DSL input discovery failed: ${op_name}")
  endif()
  file(STRINGS "${root}/inputs.list" dependencies ENCODING UTF-8)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${dependencies}")
  include("${root}/inputs.cmake")
  if(NOT _dsl_native AND NOT _dsl_aclnn)
    message(FATAL_ERROR "No Native or ACLNN export found in ${source}")
  endif()
  # aclnn 类型取注册宏的 ACLNNTYPE：DSL 算子的 L0/L2 在 op_api 手写，只支持 aclnn_exclude
  if(_dsl_aclnn AND NOT aclnn_type STREQUAL "aclnn_exclude")
    message(FATAL_ERROR
      "Register ${op_name} with add_all_modules_sources(OPTYPE ${op_name} ACLNNTYPE aclnn_exclude) "
      "before enabling DSL")
  endif()
  set(_aclnn_type "${aclnn_type}")
  set(timing_dir "${CMAKE_BINARY_DIR}/binary/${CANNBOTDSL_COMPUTE_UNIT}")
  message(STATUS "[INFO] On [${CANNBOTDSL_COMPUTE_UNIT}], [${op_name}] compiles via cannbotdsl "
                 "(native=${_dsl_native}, aclnn=${_dsl_aclnn}).")

  # Native Host 归档经 cannbotdsl_link_host 链入 ophost_cv / cust_opmaster
  if(_dsl_native)
    set(job "${op_name}_cannbotdsl_native_host")
    set(_OPKIT_NATIVE_OUTPUT "${root}/host")
    set(layout_dir "${root}/host-layout")
    cannbotdsl_schedule_host("${job}" "${_OPKIT_NATIVE_OUTPUT}" "${source}" "${inputs}"
      "${layout_dir}/layout.json" "")
    set(CANN_ROOT "${ASCEND_CANN_PACKAGE_PATH}" CACHE PATH "CANN SDK for OpKit runtime" FORCE)
    # 归档 target 登记到全局，cannbotdsl_link_host 使用
    add_subdirectory("${layout_dir}" "${root}/host-build")
    get_property(archives DIRECTORY "${layout_dir}" PROPERTY _OPKIT_NATIVE_ARCHIVE_TARGETS)
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_NATIVE_ARCHIVES ${archives})
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_NATIVE_BUILD_TARGETS "${job}")
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_NATIVE_BUILD_STAMPS "${_OPKIT_NATIVE_OUTPUT}.built")
  endif()
  # ACLNN Host 源码包由 opbuild.cmake 的 cannbotdsl_add_modules 消费
  if(_dsl_aclnn)
    # ACLNN 与 Native Host 包 ABI 不同，缓存相互独立
    set(aclnn_host "${root}/aclnn/host")
    set(aclnn_inputs "${root}/aclnn/inputs.json")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${env}
      "${ASCEND_PYTHON_EXECUTABLE}" "${builder}" ${target_args} --mode inputs --source "${source}"
      --output "${aclnn_inputs}" --aclnn-type "${_aclnn_type}"
      RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
      message(FATAL_ERROR "DSL ACLNN input discovery failed: ${op_name}")
    endif()
    set(job "${op_name}_cannbotdsl_aclnn_host")
    set(layout "${root}/aclnn/layout.json")
    cannbotdsl_schedule_host("${job}" "${aclnn_host}" "${source}" "${aclnn_inputs}"
      "${layout}" "${_aclnn_type}")
    set_property(GLOBAL PROPERTY "CANNBOTDSL_LAYOUT_${aclnn_host}" "${layout}")
    set_property(GLOBAL PROPERTY "CANNBOTDSL_BUILD_${aclnn_host}" "${job}")
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_ACLNN_PACKAGES "${aclnn_host}")
  endif()

  # 设备产物发布到 binary/<soc>/bin，由 gen_binary_info_config_json 索引
  if(ENABLE_BINARY OR ENABLE_CUSTOM)
    if(ENABLE_CUSTOM)
      set(install "${BIN_KERNEL_INSTALL_DIR}/${CANNBOTDSL_COMPUTE_UNIT}")
    else()
      set(install "${BIN_KERNEL_INSTALL_DIR}/${CANNBOTDSL_COMPUTE_UNIT}/ops_cv")
    endif()
    set(kernel_root "${root}")
    # stamp 落在 build/binary/<soc>/gen 下：build.sh 每次都会清空 build/binary，
    # 由此保证设备产物与 binary_info_config.json 的发布/索引每轮构建都重新执行，
    # 而 opkit 侧的编译缓存（cannbot_dsl/<op>/device）仍然命中，不会重复编译
    set(stamp "${timing_dir}/gen/${op_name}_cannbotdsl.kernel.built")
    add_custom_command(OUTPUT "${stamp}"
      COMMAND ${jobserver_command} "${CMAKE_COMMAND}" -E env ${env}
        "${ASCEND_PYTHON_EXECUTABLE}" "${builder}" ${target_args} ${jobs_args}
        --mode kernel --source "${source}"
        --output "${kernel_root}/device"
        --kernel-output "${CMAKE_BINARY_DIR}/binary/${CANNBOTDSL_COMPUTE_UNIT}/bin/${CANNBOTDSL_COMPUTE_UNIT}"
        --timing-dir "${timing_dir}"
        --inputs "${inputs}"
      # 按 exe_task 的日志格式补 DSL 编译记录，供 scripts/ci 的编译耗时统计消费
      COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${OPS_CV_DIR}/scripts/util/gen_cannbotdsl_exe_log.py
        --soc-dir "${timing_dir}" --soc "${CANNBOTDSL_COMPUTE_UNIT}" --op "${op_name}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${timing_dir}/gen"
      COMMAND "${CMAKE_COMMAND}" -E touch "${stamp}"
      DEPENDS ${dependencies} "${builder}" "${inputs}" VERBATIM)
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_KERNEL_STAMPS "${stamp}")
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_KERNEL_PACKAGES "${kernel_root}/device")
    # ASC 索引器会改写扫描副本里的 filePath，安装时改用 OpKit 原始 JSON；
    # OPTIONAL：部分构建（如只编 opapi 后直接 install）时该目录可能尚未生成
    install(DIRECTORY "${kernel_root}/device/kernel/${CANNBOTDSL_COMPUTE_UNIT}/" DESTINATION "${install}" OPTIONAL)
    # 带 ALL，默认构建即产出设备 kernel
    add_custom_target(${op_name}_cannbotdsl ALL DEPENDS "${stamp}")
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_KERNEL_TARGETS ${op_name}_cannbotdsl)
  endif()
endfunction()

# whole-archive 链入 Native 归档
function(_cannbotdsl_link_archives target)
  get_property(archives GLOBAL PROPERTY CANNBOTDSL_NATIVE_ARCHIVES)
  get_property(jobs GLOBAL PROPERTY CANNBOTDSL_NATIVE_BUILD_TARGETS)
  get_property(stamps GLOBAL PROPERTY CANNBOTDSL_NATIVE_BUILD_STAMPS)
  add_dependencies(${target} ${jobs})
  target_link_libraries(${target} PRIVATE "-Wl,--whole-archive" ${archives} "-Wl,--no-whole-archive")
  # Native 归档的设备装载代码引用 aclrt* 符号（如 aclrtBinaryGetFunctionByEntry，由 libacl_rt.so 导出）。
  # 与 ops-transformer 的 tiling/ophost 链接行对齐，显式链接 runtime 与 acl_rt；不依赖 opkit 经
  # ${CANN_ROOT}/lib64 传递的 ascendcl：该库会被 AscendC 编译进程和运行进程加载，其中的 libascendcl
  # 不一定是构建时的那一份，符号解析不到时整库加载失败，同库内所有 AscendC 算子的 tiling 注册一起失效。
  # ops-cv 的 AscendC 对象不引用 runtime 符号，且这两个库排在引用它们的静态库之前，需用 --no-as-needed
  # 保证它们进入 NEEDED（写法与本函数对 register 的处理一致）
  target_link_directories(${target} PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)
  target_link_libraries(${target} PRIVATE -Wl,--no-as-needed runtime acl_rt -Wl,--as-needed)
  set_property(TARGET ${target} PROPERTY _OPKIT_HOST_DEPENDS ${jobs} ${stamps})
endfunction()

# 挂设备资源并生成 OpKit registry/元数据段（仅 SHARED/MODULE 目标生效）
function(_cannbotdsl_finalize target)
  get_property(kernel_packages GLOBAL PROPERTY CANNBOTDSL_KERNEL_PACKAGES)
  set(resources)
  set(device_depends)
  set(link_soc "${CANNBOTDSL_COMPUTE_UNIT}")
  get_property(arch_units GLOBAL PROPERTY CANNBOTDSL_ARCH_COMPUTE_UNITS)
  if(arch_units)
    list(GET arch_units 0 link_soc)
  endif()
  # 索引 target 只在 binary/custom 模式存在；不存在时 finalize 跳过设备校验
  if(kernel_packages AND TARGET gen_bin_info_config_${link_soc})
    foreach(package IN LISTS kernel_packages)
      list(APPEND resources "${package}/kernel")
    endforeach()
    # opkit 生成的集成代码在该目录下发现标准索引（binary_info_config.json）
    list(APPEND resources "${CMAKE_BINARY_DIR}/binary/${link_soc}/bin")
    get_property(device_depends GLOBAL PROPERTY CANNBOTDSL_KERNEL_TARGETS)
    list(APPEND device_depends gen_bin_info_config_${link_soc})
  endif()
  set_property(TARGET ${target} PROPERTY _OPKIT_DEVICE_RESOURCES "${resources}")
  set_property(TARGET ${target} PROPERTY _OPKIT_DEVICE_DEPENDS "${device_depends}")
  _opkit_native_finalize(${target})
endfunction()

# 链入 Native 归档；cust_opmaster 是 OBJECT 库，其包装 so 要到 pack_custom 的 npu_op_package_add
# 才创建，故这里只登记延迟项（CANNBOTDSL_DEFERRED_FINALIZE），由 resolve 在包装 so 上处理
function(cannbotdsl_link_host target)
  get_property(archives GLOBAL PROPERTY CANNBOTDSL_NATIVE_ARCHIVES)
  if(NOT archives)
    return()
  endif()
  get_target_property(type ${target} TYPE)
  if(type STREQUAL "OBJECT_LIBRARY")
    set_property(GLOBAL APPEND PROPERTY CANNBOTDSL_DEFERRED_FINALIZE "${target}")
    return()
  endif()
  _cannbotdsl_link_archives(${target})
  _cannbotdsl_finalize(${target})
endfunction()

# 打包阶段调用：在 custom 包的包装 so 上补做归档链入与 finalize。
# package_name 由 pack_custom 传入（ops-cv 的包名为 cann-ops-cv-${VENDOR_NAME}-linux.${ARCH}，
# 与 npu_op_package_add 生成的包装 so target 名 ${package_name}_ascendc_<obj> 一致）
function(cannbotdsl_resolve_deferred_finalize package_name)
  get_property(pending GLOBAL PROPERTY CANNBOTDSL_DEFERRED_FINALIZE)
  if(NOT pending)
    return()
  endif()
  foreach(obj IN LISTS pending)
    set(wrap "${package_name}_ascendc_${obj}")
    if(TARGET ${wrap})
      _cannbotdsl_link_archives(${wrap})
      _cannbotdsl_finalize(${wrap})
    else()
      message(WARNING "DSL host finalize skipped: wrapper target ${wrap} not found")
    endif()
  endforeach()
  set_property(GLOBAL PROPERTY CANNBOTDSL_DEFERRED_FINALIZE "")
endfunction()

# 删除以下重复函数，使用 cmake 仓版本:
# - replace_cur_major_minor_ver
# - set_package / set_cann_package
# - set_build_dependencies / set_cann_build_dependencies
# - set_run_dependencies / set_cann_run_dependencies
# - check_pkg_build_deps / check_cann_pkg_build_deps
# - add_version_info_targets / add_cann_version_info_targets
# 以上重复函数已删除，使用 cmake 仓版本
