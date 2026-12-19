# ---------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------------------

# ######################################################################################################################
# 调用opbuild工具，生成aclnn/aclnnInner/.ini的算子信息库 等文件 generate outpath: ${ASCEND_AUTOGEN_PATH}/${sub_dir}
# ######################################################################################################################
function(gen_opbuild_target)
  set(oneValueArgs TARGET PREFIX GENACLNN OUT_DIR OUT_SUB_DIR)
  set(multiValueArgs IN_SRCS OUT_SRCS OUT_HEADERS)
  cmake_parse_arguments(OPBUILD "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
  if(NOT OPBUILD_IN_SRCS)
    message(STATUS "No ${OPBUILD_PREFIX} srcs, skip ${OPBUILD_TARGET}")
    return()
  endif()

  add_library(gen_op_host_${OPBUILD_PREFIX} SHARED ${OPBUILD_IN_SRCS})
  # 对齐 ops-math opbuild.cmake 的 gen_op_host 配置（上游已合入并 CI 验证的形态）：
  # 1) AddConfigByArch 实现位于 opbase（op_arch_helper.cpp 编入 opbase_util_objs），gen 库会被
  #    op_build 工具独立加载，须链入对象库保证符号——CANN 9.2.0-beta.2 兼容看护环境无
  #    libops_base.so，-lops_base 兜底不成立时对象库是唯一可用路径（run#3654 已验证）；
  # 2) def.cpp 引用 opbase 头（如 op_common/op_host/util/op_arch_helper.h），OPBASE_INC_DIRS
  #    须显式挂到编译目标，不能依赖链接库传递（兼容看护环境 CANN include 树无 opbase 头）
  target_link_libraries(gen_op_host_${OPBUILD_PREFIX} PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17> exe_graph register
                                                              c_sec
                                                              $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>)
  if(TARGET opbase_util_objs)
    add_dependencies(gen_op_host_${OPBUILD_PREFIX} opbase_util_objs)
  endif()
  if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/lib64/libops_base.so")
    target_link_libraries(gen_op_host_${OPBUILD_PREFIX} PRIVATE
                          -L${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/lib64 -lops_base)
  endif()
  target_compile_options(gen_op_host_${OPBUILD_PREFIX} PRIVATE -fno-common)
  target_include_directories(gen_op_host_${OPBUILD_PREFIX} PRIVATE ${OPBASE_INC_DIRS})
  string(REPLACE ";" "\;" OPS_PRODUCT_NAME "${ASCEND_COMPUTE_UNIT}")

  if(ENABLE_ASAN)
    cann_get_asan_real_path(LIBASAN_PATH)
    if(NOT LIBASAN_PATH)
      message(FATAL_ERROR "libasan.so not found, please check asan support of compiler")
    endif()
  endif()
  message("LIBASAN_PATH = ${LIBASAN_PATH}")

  add_custom_command(
          OUTPUT ${OPBUILD_OUT_SRCS} ${OPBUILD_OUT_HEADERS}
          COMMAND
          OPS_PROTO_SEPARATE=1 OPS_PROJECT_NAME=${OPBUILD_PREFIX} OPS_ACLNN_GEN=${OPBUILD_GENACLNN}
          OPS_PRODUCT_NAME=\"${OPS_PRODUCT_NAME}\"
          env LD_PRELOAD=${LIBASAN_PATH}
          env LD_LIBRARY_PATH=${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64:$ENV{LD_LIBRARY_PATH} ${OP_BUILD_TOOL}
          $<TARGET_FILE:gen_op_host_${OPBUILD_PREFIX}> ${OPBUILD_OUT_DIR}/${OPBUILD_OUT_SUB_DIR})

  add_custom_target(${OPBUILD_TARGET} DEPENDS ${OPBUILD_OUT_SRCS} ${OPBUILD_OUT_HEADERS})
  add_dependencies(${OPBUILD_TARGET} gen_op_host_${OPBUILD_PREFIX})
  if(TARGET op_build)
    add_dependencies(${OPBUILD_TARGET} op_build)
  endif()
endfunction()

function(gen_aclnn_classify host_obj prefix ori_out_srcs ori_out_headers opbuild_out_srcs opbuild_out_headers)
  get_target_property(module_sources ${host_obj} INTERFACE_SOURCES)
  set(sub_dir)
  # aclnn\aclnnExc以aclnn开头，aclnnInner以aclnnInner开头
  if("${prefix}" STREQUAL "aclnn")
    set(file_prefix "aclnn")
    set(need_gen_aclnn 1)
  elseif("${prefix}" STREQUAL "aclnnInner")
    set(sub_dir inner)
    set(file_prefix "aclnnInner")
    set(need_gen_aclnn 1)
  elseif("${prefix}" STREQUAL "aclnnExc")
    set(sub_dir exc)
    set(file_prefix "aclnn")
    set(need_gen_aclnn 0)
  else()
    message(FATAL_ERROR "UnSupported aclnn prefix type, must be in aclnn/aclnnInner/aclnnExc")
  endif()

  set(out_src_path ${ASCEND_AUTOGEN_PATH}/${sub_dir})
  file(MAKE_DIRECTORY ${out_src_path})
  get_filename_component(out_src_path ${out_src_path} REALPATH)
  set(in_srcs)
  set(out_srcs)
  set(out_headers)
  if(module_sources)
    foreach(file ${module_sources})
      get_filename_component(name_without_ext ${file} NAME_WE)
      string(REGEX REPLACE "_def$" "" _op_name ${name_without_ext})
      list(APPEND in_srcs ${file})
      list(APPEND out_srcs ${out_src_path}/${file_prefix}_${_op_name}.cpp)
      list(APPEND out_headers ${out_src_path}/${file_prefix}_${_op_name}.h)
    endforeach()
  endif()
  # opbuild_gen_aclnn/opbuild_gen_aclnnInner/opbuild_gen_aclnnExc
  gen_opbuild_target(
          TARGET opbuild_gen_${prefix} PREFIX ${prefix} GENACLNN ${need_gen_aclnn} IN_SRCS "${in_srcs}" OUT_SRCS
          "${out_srcs}" OUT_HEADERS "${out_headers}" OUT_DIR ${ASCEND_AUTOGEN_PATH} OUT_SUB_DIR ${sub_dir})
  if("${prefix}" STREQUAL "aclnnExc")
    get_target_property(exclude_headers ${OPHOST_NAME}_aclnn_exclude_headers INTERFACE_SOURCES)
    if(exclude_headers)
      set(${opbuild_out_headers} ${ori_out_headers} ${exclude_headers} PARENT_SCOPE)
    endif()
  else()
    set(${opbuild_out_srcs} ${ori_out_srcs} ${out_srcs} PARENT_SCOPE)
    set(${opbuild_out_headers} ${ori_out_headers} ${out_headers} PARENT_SCOPE)
  endif()
endfunction()

# 引入 opkit runtime 构建目录：其 CMakeLists 读缓存默认值，这里临时改写并在退出时还原
function(_cannbotdsl_add_runtime source)
  set(temporary_cache)
  set(CANN_ROOT "${ASCEND_CANN_PACKAGE_PATH}")
  # DirectInvoke 依赖的 opbase 头，在 FindOPBASE 结果的 nnopbase 子目录
  set(OPBASE_INCLUDE_DIR "${OPBASE_INC_DIR}/nnopbase")
  set(OPBASE_LIBRARY nnopbase)
  foreach(variable CANN_ROOT OPBASE_INCLUDE_DIR OPBASE_LIBRARY)
    if(DEFINED CACHE{${variable}})
      get_property(${variable}_type CACHE "${variable}" PROPERTY TYPE)
      set_property(CACHE "${variable}" PROPERTY TYPE STRING)
    else()
      set(${variable} "${${variable}}" CACHE STRING "Scoped OpKit dependency")
      list(APPEND temporary_cache "${variable}")
    endif()
  endforeach()
  add_subdirectory("${source}" "${CMAKE_BINARY_DIR}/cannbot_dsl/runtime")
  foreach(variable CANN_ROOT OPBASE_INCLUDE_DIR OPBASE_LIBRARY)
    if(variable IN_LIST temporary_cache)
      unset(${variable} CACHE)
    else()
      set_property(CACHE "${variable}" PROPERTY TYPE "${${variable}_type}")
    endif()
  endforeach()
endfunction()

# ACLNN Host 源码包编进 ${OPHOST_NAME}_cannbotdsl_opapi_obj（PIC）；
# aclnn 公共头并入 master header，internal.map 限制对外符号
function(cannbotdsl_add_modules out_headers)
  get_filename_component(dsl_root "${CMAKE_BINARY_DIR}/cannbot_dsl" ABSOLUTE)
  set(headers)
  set(map "{ local:\n")
  set(obj ${OPHOST_NAME}_cannbotdsl_opapi_obj)
  add_library(${obj} OBJECT)
  set_target_properties(${obj} PROPERTIES POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
  # 生成代码不按手写标准卡告警
  target_compile_options(${obj} PRIVATE -fno-fast-math -ffp-contract=off -Wno-error)
  get_property(packages GLOBAL PROPERTY CANNBOTDSL_ACLNN_PACKAGES)
  foreach(stage IN LISTS packages)
    get_property(layout GLOBAL PROPERTY "CANNBOTDSL_LAYOUT_${stage}")
    file(READ "${layout}" package)
    string(JSON aclnn_type GET "${package}" aclnn_type)
    string(JSON runtime GET "${package}" runtime)
    get_property(job GLOBAL PROPERTY "CANNBOTDSL_BUILD_${stage}")
    add_dependencies(${obj} ${job})
    if(TARGET ${OPHOST_NAME}_opapi_obj)
      add_dependencies(${OPHOST_NAME}_opapi_obj ${job})
    endif()
    # runtime 只建一次
    if(NOT TARGET opkit_runtime)
      _cannbotdsl_add_runtime("${runtime}")
    endif()
    target_link_libraries(${obj} PUBLIC opkit::runtime register)
    if(TARGET ${OPHOST_NAME}_opapi_obj)
      target_link_libraries(${OPHOST_NAME}_opapi_obj PRIVATE opkit::runtime)
    endif()
    string(JSON last LENGTH "${package}" operators)
    math(EXPR last "${last} - 1")
    foreach(index RANGE ${last})
      string(JSON operator GET "${package}" operators ${index})
      string(JSON module GET "${package}" modules "${operator}")
      get_filename_component(stem "${module}" NAME)
      # 通知手写 L0：DSL host 包已链入（统一宏，各算子写法一致）
      target_compile_definitions(${OPHOST_NAME}_opapi_obj PRIVATE CANNBOTDSL_ACLNN)
      set(header "aclnn_${stem}.h")
      set(module_dir "${stage}/${module}")
      set(sources)
      string(JSON source_count LENGTH "${package}" sources "${operator}")
      math(EXPR last_source "${source_count} - 1")
      foreach(source_index RANGE ${last_source})
        string(JSON source GET "${package}" sources "${operator}" ${source_index})
        list(APPEND sources "${stage}/${source}")
      endforeach()
      set_source_files_properties(${sources} PROPERTIES GENERATED TRUE)
      # aclnn 类型断言 L2 入口符号存在
      if(aclnn_type STREQUAL "aclnn")
        target_link_options(${obj} INTERFACE
          "LINKER:--require-defined=aclnn${operator}"
          "LINKER:--require-defined=aclnn${operator}GetWorkspaceSize")
      endif()
      target_sources(${obj} PRIVATE ${sources})
      target_include_directories(${obj} PRIVATE "${module_dir}" "${module_dir}/op_host" "${module_dir}/op_api")
      if(TARGET ${OPHOST_NAME}_opapi_obj)
        target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE "${module_dir}/op_api")
      endif()
      string(APPEND map "  Prepare${operator};\n  ${operator}L0Contract;\n  OpKitPrepareDirectInvoke${operator};\n")
      if(aclnn_type STREQUAL "aclnn")
        # 公共头恢复 default 可见性，仅经此头导出 API
        set(public_contract "${dsl_root}/${operator}/public_api.h")
        file(CONFIGURE OUTPUT "${public_contract}" CONTENT "#pragma GCC visibility push(default)\n#include \"${module_dir}/op_api/${header}\"\n#pragma GCC visibility pop\n")
        set_property(SOURCE ${sources} APPEND PROPERTY COMPILE_OPTIONS "-include" "${public_contract}")
        if(header IN_LIST headers)
          message(FATAL_ERROR "Duplicate DSL public header: ${header}")
        endif()
        list(APPEND headers "${header}")
        list(APPEND ${out_headers} "${module_dir}/op_api/${header}")
      endif()
    endforeach()
  endforeach()
  string(APPEND map "};\n")
  set(map_file "${CMAKE_CURRENT_BINARY_DIR}/cannbot_dsl/internal.map")
  file(CONFIGURE OUTPUT "${map_file}" CONTENT "${map}" @ONLY)
  target_link_options(${obj} INTERFACE "LINKER:-z,defs"
    "LINKER:--exclude-libs,libopkit_runtime.a" "LINKER:--version-script=${map_file}")
  set_property(TARGET ${obj} PROPERTY INTERFACE_LINK_DEPENDS "${map_file}")
  set(${out_headers} "${${out_headers}}" PARENT_SCOPE)
endfunction()

function(gen_aclnn_master_header aclnn_master_header_name aclnn_master_header opbuild_out_headers)
  # 规范化，防止生成的代码编译失败
  string(REGEX REPLACE "[^a-zA-Z0-9_]" "_" aclnn_master_header_name "${aclnn_master_header_name}")
  string(TOUPPER ${aclnn_master_header_name} aclnn_master_header_name)

  # 生成include内容
  set(aclnn_all_header_include_content "")
  foreach(header_file ${opbuild_out_headers})
    get_filename_component(header_name ${header_file} NAME)
    set(aclnn_all_header_include_content "${aclnn_all_header_include_content}#include \"${header_name}\"\n")
  endforeach()

  # 根据模板生成头文件
  message(STATUS "create aclnn master header file: ${aclnn_master_header}")
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/aclnn_ops_cv.h.in"
    "${aclnn_master_header}"
    @ONLY
  )
endfunction()

function(gen_aclnn_with_opdef)
  set(opbuild_out_srcs)
  set(opbuild_out_headers)
  # DSL 的 ACLNN 包先于常规归类收集，与手写算子走同一出口（master header / install）
  get_property(dsl_packages GLOBAL PROPERTY CANNBOTDSL_ACLNN_PACKAGES)
  if(dsl_packages)
    cannbotdsl_add_modules(opbuild_out_headers)
  endif()
  gen_aclnn_classify(${OPHOST_NAME}_opdef_aclnn_obj aclnn "${opbuild_out_srcs}" "${opbuild_out_headers}"
                     opbuild_out_srcs opbuild_out_headers)
  gen_aclnn_classify(${OPHOST_NAME}_opdef_aclnn_inner_obj aclnnInner "${opbuild_out_srcs}" "${opbuild_out_headers}"
                     opbuild_out_srcs opbuild_out_headers)
  gen_aclnn_classify(${OPHOST_NAME}_opdef_aclnn_exclude_obj aclnnExc "${opbuild_out_srcs}" "${opbuild_out_headers}"
                     opbuild_out_srcs opbuild_out_headers)

  # 创建汇总头文件
  if(ENABLE_CUSTOM)
    set(aclnn_master_header_name "aclnn_ops_cv_${VENDOR_NAME}")
  else()
    set(aclnn_master_header_name "aclnn_ops_cv")
  endif()
  set(aclnn_master_header "${CMAKE_CURRENT_BINARY_DIR}/${aclnn_master_header_name}.h")
  gen_aclnn_master_header(${aclnn_master_header_name} "${aclnn_master_header}" "${opbuild_out_headers}")

  # 将头文件安装到packages/vendors/vendor_name/op_api/include
  if(ENABLE_PACKAGE)
    if(ENABLE_CUSTOM)
      install(FILES ${opbuild_out_headers} DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL)
      install(FILES ${aclnn_master_header} DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL)
    else()
      install(FILES ${opbuild_out_headers} DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL)
      install(FILES ${aclnn_master_header} DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL)
      install(FILES ${opbuild_out_headers} DESTINATION ${ACLNN_INC_LEVEL2_INSTALL_DIR} OPTIONAL)
      install(FILES ${aclnn_master_header} DESTINATION ${ACLNN_INC_LEVEL2_INSTALL_DIR} OPTIONAL)
      install(CODE "
        set(level2_dest \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${ACLNN_INC_LEVEL2_INSTALL_DIR}\")
        foreach(h ${opbuild_out_headers} ${aclnn_master_header})
          get_filename_component(h_name \"\${h}\" NAME)
          set(dest_file \"\${level2_dest}/\${h_name}\")
          if(EXISTS \"\${dest_file}\")
            execute_process(
              COMMAND ${ASCEND_PYTHON_EXECUTABLE} \"${PROJECT_SOURCE_DIR}/scripts/util/add_deprecation_warning.py\" \"\${dest_file}\"
            )
          endif()
        endforeach()
      ")
    endif()
    if(ENABLE_STATIC)
      install(FILES ${opbuild_out_headers} DESTINATION ${STATIC_ACLNN_INC_INSTALL_DIR} OPTIONAL)
      install(FILES ${opbuild_out_headers} DESTINATION "${STATIC_ACLNN_INC_INSTALL_DIR}/aclnnop" OPTIONAL)
      install(FILES ${aclnn_master_header} DESTINATION ${STATIC_ACLNN_INC_INSTALL_DIR} OPTIONAL)
      install(FILES ${aclnn_master_header} DESTINATION "${STATIC_ACLNN_INC_INSTALL_DIR}/aclnnop" OPTIONAL)
      if(NOT ENABLE_CUSTOM)
        install(FILES ${opbuild_out_headers} DESTINATION ${STATIC_ACLNN_INC_LEVEL2_INSTALL_DIR} OPTIONAL)
        install(FILES ${aclnn_master_header} DESTINATION ${STATIC_ACLNN_INC_LEVEL2_INSTALL_DIR} OPTIONAL)
      endif()
    endif()
  endif()

  # ascendc_impl_gen depends opbuild_custom_gen_aclnn_all, for opbuild will generate .ini
  set(dependency_list)
  if(TARGET opbuild_gen_aclnn)
    list(APPEND dependency_list opbuild_gen_aclnn)
  endif()
  if(TARGET opbuild_gen_aclnnInner)
    list(APPEND dependency_list opbuild_gen_aclnnInner)
  endif()
  if(TARGET opbuild_gen_aclnnExc)
    list(APPEND dependency_list opbuild_gen_aclnnExc)
  endif()
  if(NOT dependency_list)
    message(STATUS "no operator info to generate")
    return()
  endif()
  set(kernel_src_commands)
  if(KERNEL_SRC_LIST)
    string(JOIN "," kernel_srcs ${KERNEL_SRC_LIST})
    foreach(compute_unit IN LISTS ASCEND_COMPUTE_UNIT)
      foreach(subdir "" /inner /exc)
        list(APPEND kernel_src_commands COMMAND ${ASCEND_PYTHON_EXECUTABLE}
             "${OPS_CV_DIR}/scripts/util/insert_kernel_src.py"
             "${kernel_srcs}" "${ASCEND_AUTOGEN_PATH}${subdir}" "${compute_unit}")
      endforeach()
    endforeach()
  endif()
  add_custom_target(opbuild_custom_gen_aclnn_all
    COMMAND python3 ${PROJECT_SOURCE_DIR}/scripts/util/modify_gen_aclnn_static.py ${CMAKE_BINARY_DIR}
    ${kernel_src_commands}
    VERBATIM
    )
  add_dependencies(opbuild_custom_gen_aclnn_all ${dependency_list})
  if(opbuild_out_srcs)
    set_source_files_properties(${opbuild_out_srcs} PROPERTIES GENERATED TRUE)
    add_library(opbuild_gen_aclnn_all OBJECT ${opbuild_out_srcs})
    add_dependencies(opbuild_gen_aclnn_all opbuild_custom_gen_aclnn_all)
    target_include_directories(opbuild_gen_aclnn_all PRIVATE ${OPAPI_INCLUDE})
  endif()
endfunction()

function(opbuild_aicpu_ini)
  message(STATUS "Opbuild generating sources")
  message("ARGN: ${ARGN}")
  cmake_parse_arguments(OPBUILD "" "OUT_DIR;PROJECT_NAME;ACCESS_PREFIX;ENABLE_SOURCE" "OPS_SRC" ${ARGN})
 	execute_process(COMMAND ${CMAKE_CXX_COMPILER} -g -fPIC -shared -std=c++11 ${OPBUILD_OPS_SRC} -D_GLIBCXX_USE_CXX11_ABI=0
                  -I ${ASCEND_CANN_PACKAGE_PATH}/include -I ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel -L ${ASCEND_CANN_PACKAGE_PATH}/lib64 -lexe_graph -lregister -ltiling_api
                  -o ${OPBUILD_OUT_DIR}/libaicpu_ops.so
                  RESULT_VARIABLE EXEC_RESULT
                  OUTPUT_VARIABLE EXEC_INFO
                  ERROR_VARIABLE  EXEC_ERROR
 	)
 	if (${EXEC_RESULT})
    message("build ops lib info: ${EXEC_INFO}")
    message("build ops lib error: ${EXEC_ERROR}")
    message(FATAL_ERROR "opbuild run failed!")
  endif()
    set(proj_env "")
    set(prefix_env "")
    if (NOT "${OPBUILD_PROJECT_NAME}x" STREQUAL "x")
      set(proj_env "OPS_PROJECT_NAME=${OPBUILD_PROJECT_NAME}")
    endif()
    if (NOT "${OPBUILD_ACCESS_PREFIX}x" STREQUAL "x")
      set(prefix_env "OPS_DIRECT_ACCESS_PREFIX=${OPBUILD_ACCESS_PREFIX}")
    endif()
    set(asan_env "LD_PRELOAD=")
    if(ENABLE_ASAN)
      cann_get_asan_real_path(LIBASAN_PATH)
      if(NOT LIBASAN_PATH)
        message(FATAL_ERROR "libasan.so not found, please check asan support of compiler")
      endif()
      set(asan_env "LD_PRELOAD=${LIBASAN_PATH}")
    endif()
    execute_process(COMMAND ${CMAKE_COMMAND} -E env ENABLE_SOURCE_PACKAGE=${OPBUILD_ENABLE_SOURCE}
                    ${proj_env} ${prefix_env} ${asan_env} ${OP_BUILD_TOOL}
                    ${OPBUILD_OUT_DIR}/libaicpu_ops.so ${OPBUILD_OUT_DIR}  --aicpu
                    RESULT_VARIABLE EXEC_RESULT
                    OUTPUT_VARIABLE EXEC_INFO
                    ERROR_VARIABLE  EXEC_ERROR
 	  )
 	  if (${EXEC_RESULT})
        message("opbuild ops info: ${EXEC_INFO}")
        message("opbuild ops error: ${EXEC_ERROR}")
 	  endif()
    message(STATUS "Opbuild generating sources - done")
endfunction()
