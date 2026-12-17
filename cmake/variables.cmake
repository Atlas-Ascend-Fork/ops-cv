# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------


set(COMMON_NAME common_${PKG_NAME})
set(OPHOST_NAME ophost_${PKG_NAME})
set(OPSTATIC_NAME cann_${PKG_NAME}_static)
set(OPAPI_NAME opapi_${PKG_NAME})
set(OPGRAPH_NAME opgraph_${PKG_NAME})
set(OP_GRAPH_NAME op_graph_${PKG_NAME})
set(GRAPH_PLUGIN_NAME graph_plugin_${PKG_NAME})
set(ONNX_PLUGIN_NAME oponnx_plugin_${PKG_NAME})
set(TF_PLUGIN_NAME optf_plugin_${PKG_NAME})

set(OP_CATEGORY_LIST "image" "objdetect" "examples")

# interface, 用于收集aclnn/aclnn_inner/aclnn_exclude的def文件
add_library(${OPHOST_NAME}_opdef_aclnn_obj INTERFACE)
add_library(${OPHOST_NAME}_opdef_aclnn_inner_obj INTERFACE)
add_library(${OPHOST_NAME}_opdef_aclnn_exclude_obj INTERFACE)
add_library(${OPHOST_NAME}_aclnn_exclude_headers INTERFACE)
# interface, 用于收集ops proto头文件
add_library(${OP_GRAPH_NAME}_proto_headers INTERFACE)

set(OP_GRAPH_MODULE_NAME ${PKG_NAME}_op_graph_ut)

# global variables
# 需要编译的算子
set(NEED_COMPILE_OPS "${ASCEND_OP_NAME}" CACHE STRING "Need to be compiled Ops" FORCE)
# 已编译的算子
set(COMPILED_OPS CACHE STRING "Compiled Ops" FORCE)
set(COMPILED_OP_DIRS CACHE STRING "Compiled Ops Dirs" FORCE)
foreach(config_list KERNEL_SRC_LIST SIMPLIFIED_KEY_LIST IMPL_MODE_LIST AUTO_SYNC_LIST OPTION_LIST)
  set(${config_list} "" CACHE INTERNAL "Kernel source configuration" FORCE)
endforeach()
set(ENABLE_AUTO_TF_PLUGIN_SOURCES OFF CACHE BOOL "Enable automatic collection of framework/*_tf_plugin.cpp")

# src path
get_filename_component(OPS_CV_CMAKE_DIR            "${OPS_CV_DIR}/cmake"                               REALPATH)
get_filename_component(OPS_CV_COMMON_INC           "${OPS_CV_DIR}/common/inc"                          REALPATH)
get_filename_component(OPS_CV_COMMON_INC_COMMON    "${OPS_CV_COMMON_INC}/common"                       REALPATH)
get_filename_component(OPS_CV_COMMON_INC_EXTERNAL  "${OPS_CV_COMMON_INC}/external"                     REALPATH)
get_filename_component(OPS_CV_COMMON_INC_HEADERS   "${OPS_CV_COMMON_INC_EXTERNAL}/aclnn_kernels"       REALPATH)
get_filename_component(OPS_KERNEL_BINARY_SCRIPT    "${OPS_CV_DIR}/scripts/kernel/binary_script"        REALPATH)
get_filename_component(OPS_KERNEL_BINARY_CONFIG    "${OPS_CV_DIR}/scripts/kernel/binary_config"        REALPATH)

# python
if(NOT DEFINED ASCEND_PYTHON_EXECUTABLE)
  set(ASCEND_PYTHON_EXECUTABLE python3 CACHE STRING "")
endif()

# install path
if(ENABLE_CUSTOM)
  # custom package install path
  set(PATH_NAME "${VENDOR_NAME}_cv")

  set(ACLNN_INC_INSTALL_DIR           packages/vendors/${PATH_NAME}/op_api/include)
  set(ACLNN_LIB_INSTALL_DIR           packages/vendors/${PATH_NAME}/op_api/lib)
  set(OPS_INFO_INSTALL_DIR            packages/vendors/${PATH_NAME}/op_impl/ai_core/tbe/config)
  set(IMPL_INSTALL_DIR                packages/vendors/${PATH_NAME}/op_impl/ai_core/tbe/${PATH_NAME}_impl/ascendc)
  set(IMPL_DYNAMIC_INSTALL_DIR        packages/vendors/${PATH_NAME}/op_impl/ai_core/tbe/${PATH_NAME}_impl/dynamic)
  set(BIN_KERNEL_INSTALL_DIR          packages/vendors/${PATH_NAME}/op_impl/ai_core/tbe/kernel)
  set(BIN_STATIC_INSTALL_DIR          packages/vendors/${PATH_NAME}/op_impl/ai_core/tbe/static)
  set(BIN_KERNEL_CONFIG_INSTALL_DIR   packages/vendors/${PATH_NAME}/op_impl/ai_core/tbe/kernel/config)
  set(OPTILING_INSTALL_DIR            packages/vendors/${PATH_NAME}/op_impl/ai_core/tbe/op_tiling/)
  set(OPTILING_LIB_INSTALL_DIR        packages/vendors/${PATH_NAME}/op_impl/ai_core/tbe/op_tiling/lib/linux/${CMAKE_SYSTEM_PROCESSOR})
  set(OPPROTO_INC_INSTALL_DIR         packages/vendors/${PATH_NAME}/op_proto/inc)
  set(OPPROTO_LIB_INSTALL_DIR         packages/vendors/${PATH_NAME}/op_proto/lib/linux/${CMAKE_SYSTEM_PROCESSOR})
  set(AICPU_KERNEL_IMPL               packages/vendors/${PATH_NAME}/op_impl/cpu/aicpu_kernel/impl)
  set(AICPU_JSON_CONFIG               packages/vendors/${PATH_NAME}/op_impl/cpu/config)
  set(CUST_AICPU_OP_PROTO             packages/vendors/${PATH_NAME}/op_proto)
  set(ES_INC_INSTALL_DIR              packages/vendors/${VENDOR_PACKAGE_NAME}/op_proto/es/include)
  set(ES_LIB_INSTALL_DIR              packages/vendors/${VENDOR_PACKAGE_NAME}/op_proto/es/lib/linux/${CMAKE_SYSTEM_PROCESSOR})
  set(VERSION_INFO_INSTALL_DIR        packages/vendors/${PATH_NAME}/)
else()
  # built-in package install path
  set(OPP_PREFIX "opp")
  set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME ops-cv)

  set(ACLNN_INC_INSTALL_DIR           ${CMAKE_SYSTEM_PROCESSOR}-linux/include/aclnnop)
  set(ACLNN_INC_LEVEL2_INSTALL_DIR    ${CMAKE_SYSTEM_PROCESSOR}-linux/include/aclnnop/level2)
  set(ACLNN_LIB_INSTALL_DIR           ${CMAKE_SYSTEM_PROCESSOR}-linux/lib64)
  set(OPS_INFO_INSTALL_DIR            ${OPP_PREFIX}/built-in/op_impl/ai_core/tbe/config)
  set(IMPL_INSTALL_DIR                ${OPP_PREFIX}/built-in/op_impl/ai_core/tbe/impl/ops_cv/ascendc)
  set(IMPL_DYNAMIC_INSTALL_DIR        ${OPP_PREFIX}/built-in/op_impl/ai_core/tbe/impl/ops_cv/dynamic)
  set(BIN_KERNEL_INSTALL_DIR          ${OPP_PREFIX}/built-in/op_impl/ai_core/tbe/kernel)
  set(BIN_STATIC_INSTALL_DIR          ${OPP_PREFIX}/built-in/op_impl/ai_core/tbe/static)
  set(BIN_KERNEL_CONFIG_INSTALL_DIR   ${OPP_PREFIX}/built-in/op_impl/ai_core/tbe/kernel/config)
  set(OPHOST_INC_INSTALL_PATH         ${OPP_PREFIX}/built-in/op_impl/ai_core/tbe/op_host/include)
  set(OPHOST_LIB_INSTALL_PATH         ${OPP_PREFIX}/built-in/op_impl/ai_core/tbe/op_host/lib/linux/${CMAKE_SYSTEM_PROCESSOR})
  set(AICPU_KERNEL_IMPL               ${OPP_PREFIX}/built-in/op_impl/aicpu/kernel)
  set(AICPU_JSON_CONFIG               ${OPP_PREFIX}/built-in/op_impl/aicpu/config)
  set(AICPU_HOST_KERNEL_IMPL          ${OPP_PREFIX}/built-in/op_impl/host_cpu)
  set(OPTILING_LIB_INSTALL_DIR        ${OPHOST_LIB_INSTALL_PATH})
  set(OPGRAPH_INC_INSTALL_DIR         ${OPP_PREFIX}/built-in/op_graph/inc)
  set(OPGRAPH_LIB_INSTALL_DIR         ${OPP_PREFIX}/built-in/op_graph/lib/linux/${CMAKE_SYSTEM_PROCESSOR})
  set(ONNX_PLUGIN_LIB_INSTALL_DIR     ${OPP_PREFIX}/built-in/framework/onnx)
  set(TF_PLUGIN_LIB_INSTALL_DIR       ${OPP_PREFIX}/built-in/framework/tensorflow)
  set(COMMON_INC_INSTALL_DIR          ${CMAKE_SYSTEM_PROCESSOR}-linux/include)
  set(COMMON_LIB_INSTALL_DIR          ops_cv/lib)
  set(VERSION_INFO_INSTALL_DIR        ${CMAKE_SYSTEM_PROCESSOR}-linux)
  set(WHL_INSTALL_DIR                 ops_cv)
endif()

if(ENABLE_STATIC)
  set(STATIC_LIBRARY_FILES_DIR ${CMAKE_BINARY_DIR}/static_library_files)
  set(STATIC_BIN_INSTALL_DIR ${CMAKE_BINARY_DIR}/static_library_files/lib64)
  set(STATIC_ACLNN_INC_INSTALL_DIR ${CMAKE_BINARY_DIR}/static_library_files/include)
  set(STATIC_ACLNN_INC_LEVEL2_INSTALL_DIR ${CMAKE_BINARY_DIR}/static_library_files/include)
  set(STATIC_OPHOST_INC_INSTALL_PATH ${CMAKE_BINARY_DIR}/static_library_files/include)
  set(STATIC_COMMON_INC_INSTALL_DIR ${CMAKE_BINARY_DIR}/static_library_files/include)
  set(STATIC_ES_INC_INSTALL_DIR ${CMAKE_BINARY_DIR}/static_library_files/include)
  file(REMOVE_RECURSE ${STATIC_LIBRARY_FILES_DIR})
  file(MAKE_DIRECTORY ${STATIC_LIBRARY_FILES_DIR})
  file(MAKE_DIRECTORY ${STATIC_BIN_INSTALL_DIR})
  file(MAKE_DIRECTORY ${STATIC_ACLNN_INC_INSTALL_DIR})
endif()

# util path
set(ASCEND_TENSOR_COMPILER_PATH ${ASCEND_DIR}/compiler)
set(ASCEND_CCEC_COMPILER_PATH ${ASCEND_TENSOR_COMPILER_PATH}/ccec_compiler/bin)
set(OP_BUILD_TOOL ${ASCEND_DIR}/tools/opbuild/op_build)

set(UT_PATH ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut)

# output path
set(ASCEND_AUTOGEN_PATH     ${CMAKE_BINARY_DIR}/autogen)
set(ASCEND_KERNEL_SRC_DST   ${CMAKE_BINARY_DIR}/tbe/ascendc)
set(ASCEND_KERNEL_CONF_DST  ${CMAKE_BINARY_DIR}/tbe/config)
set(ASCEND_GRAPH_CONF_DST   ${CMAKE_BINARY_DIR}/tbe/graph)
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})
file(MAKE_DIRECTORY ${ASCEND_KERNEL_SRC_DST})
file(MAKE_DIRECTORY ${ASCEND_KERNEL_CONF_DST})
file(MAKE_DIRECTORY ${ASCEND_GRAPH_CONF_DST})
set(CUSTOM_COMPILE_OPTIONS "custom_compile_options.ini")
set(CUSTOM_OPC_OPTIONS "custom_opc_options.ini")
execute_process(
  COMMAND rm -rf ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS}
  COMMAND rm -rf ${ASCEND_AUTOGEN_PATH}/${CUSTOM_OPC_OPTIONS}
  COMMAND touch ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS}
  COMMAND touch ${ASCEND_AUTOGEN_PATH}/${CUSTOM_OPC_OPTIONS}
)

# pack path
set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR}/build_out)

set(OPAPI_INCLUDE
  ${OPBASE_INC_DIRS}
  ${C_SEC_INCLUDE}
  ${PLATFORM_INC_DIRS}
  ${METADEF_INCLUDE_DIRS}
  ${NNOPBASE_INCLUDE_DIRS}
  ${NPURUNTIME_INCLUDE_DIRS}
  ${AICPU_INC_DIRS}
  ${OPS_CV_DIR}/
  ${OPS_CV_DIR}/common/inc
  ${OPS_CV_DIR}/common/inc/op_api
  ${OPS_CV_DIR}/common/stub/op_api
  ${TOP_DIR}/output/${PRODUCT}/aclnnop_resource
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc/profiling  # include profiling/prof_common.h
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include
  ${TOP_DIR}/runtime/include/dfx
)

set(OP_TILING_INCLUDE
  ${OPBASE_INC_DIRS}
  ${C_SEC_INCLUDE}
  ${PLATFORM_INC_DIRS}
  ${METADEF_INCLUDE_DIRS}
  ${TILINGAPI_INC_DIRS}
  ${NPURUNTIME_INCLUDE_DIRS}
  ${OPS_CV_DIR}
  ${OPS_CV_DIR}/common/inc/
)

set(OP_PROTO_INCLUDE
  ${OPBASE_INC_DIRS}
  ${C_SEC_INCLUDE}
  ${METADEF_INCLUDE_DIRS}
  ${NPURUNTIME_INCLUDE_DIRS}
  ${TOP_DIR}/runtime/pkg_inc
  ${OPS_CV_DIR}/common/inc/op_api
)

set(OP_PROTO_PATH_LIST )

file(GLOB_RECURSE OP_PROTO_FILES "*_proto.h")

foreach(OP_PROTO_FILE ${OP_PROTO_FILES})
  # message(STATUS "=== debug OP_PROTO_FILE: ${OP_PROTO_FILE}")
  get_filename_component(OP_PROTO_PATH ${OP_PROTO_FILE} PATH)
  # message(STATUS "=== debug OP_PROTO_PATH: ${OP_PROTO_PATH}")
  list(APPEND OP_PROTO_PATH_LIST ${OP_PROTO_PATH})
endforeach()

set(ONNX_PLUGIN_COMMON_INCLUDE
  ${OPS_CV_DIR}/common/inc/framework
  ${OPS_CV_DIR}/common/inc/op_graph
  ${OPS_CV_DIR}/common/stub/inc/framework
  ${OP_PROTO_PATH_LIST}
)

set(TF_PLUGIN_COMMON_INCLUDE
  ${OPS_CV_DIR}/common/inc/framework
  ${OPS_CV_DIR}/common/inc/op_graph
  ${OPS_CV_DIR}/common/stub/inc/framework
  ${OP_PROTO_PATH_LIST}
)

set(AICPU_INCLUDE
  ${OPBASE_INC_DIRS}
  ${AICPU_INC_DIRS}
  ${C_SEC_INCLUDE}
  ${NNOPBASE_INCLUDE_DIRS}
  ${HCCL_EXTERNAL_INCLUDE}
  ${OPS_CV_DIR}/common/inc
  ${OPS_CV_DIR}/common/inc/op_api
  ${METADEF_INCLUDE_DIRS}
)

set(AICPU_DEFINITIONS
  -O2
  -std=c++14
  -fstack-protector-all
  -fvisibility-inlines-hidden
  -fvisibility=hidden
  -frename-registers
  -fpeel-loops
  -DEIGEN_NO_DEBUG
  -DEIGEN_MPL2_ONLY
  -DNDEBUG
  -DEIGEN_HAS_CXX11_MATH
  -DEIGEN_OS_GNULINUX
  -DEigen=ascend_Eigen
  -fno-common
  -fPIC
)

set(OPS_CATEGORY_LIST
  "image"
  "objdetect"
)

# mapping of soc full name and short name
set(SHORT_NAME_LIST "ascend910_93" "ascend950" "ascend350" "ascend910b" "ascend910" "ascend310p" "ascend310n")
set(FULL_NAME_LIST "ascend910_9391" "ascend950PR_9599" "ascend350_355e" "ascend910B1" "ascend910A" "ascend310P1" "ascend310n")
