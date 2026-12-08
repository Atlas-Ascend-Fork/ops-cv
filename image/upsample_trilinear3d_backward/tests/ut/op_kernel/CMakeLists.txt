# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if (UT_TEST_ALL OR OP_KERNEL_UT)
set(upsample_trilinear3d_backward_tiling_files
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/upsample_trilinear3d_backward_tiling_func.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/upsample_trilinear3d_backward_tiling_arch35.cpp
    )
    # 910b: 原始 AddOpTestCase(不改动)
    AddOpTestCase(upsample_trilinear3d_backward "ascend910B1" "" "${upsample_trilinear3d_backward_tiling_files}")
    # 950: 覆盖 CMAKE_CURRENT_SOURCE_DIR 使 AddOpTestCase 的 file(GLOB) 扫描 arch35/ 目录,
    # 同时将正确的算子名追加到 ASCEND_OP_NAME 以通过函数内部的 op 名校验
    #
    # ⚠️ 维护性风险说明(检视意见 tid-205166916), 依赖 ut.cmake 内部实现, 变更时需同步检查此处:
    #   1. 依赖 AddOpTestCase(cmake/ut.cmake:438) 从 CMAKE_CURRENT_SOURCE_DIR 目录层级推导 OP_NAME
    #      (arch35/ 下推导得到伪名 "tests") 与 file(GLOB test_${opName}*.cpp) 扫描路径;
    #      ut.cmake 若调整目录推导/ASCEND_OP_NAME 校验/glob 逻辑, 本块会【静默失效】(op 被跳过或用例漏编)。
    #   2. 不平铺用例的缘由: glob(test_${opName}*.cpp) 不分 soc, 平铺到本目录后 910b/950 双 soc 用例
    #      会被两个 soc 目标同时命中——950 用例引用 950 专用 simt_api 头(asc_simt.h)无法在 910b
    #      目标编译, 910b 用例也不应注册进 950 runner; 本算子为双 soc 用例, 不满足单 soc 平铺前提。
    #   3. 迁移方向: 待 ut.cmake 演进为支持显式测试目录/用例文件参数(或按 soc 过滤用例文件)后,
    #      本块应随之改写并移除 ASCEND_OP_NAME 伪名与 CMAKE_CURRENT_SOURCE_DIR 覆写。
    # 门控: 仅当本算子被选中(ASCEND_OP_NAME 含本算子, 或为空表示全量)时才注册 950 arch35 用例,
    # 否则伪名 "tests" 会骗过 AddOpTestCase 的算子过滤, 把本算子用例混入其它算子的 UT 构建
    list(FIND ASCEND_OP_NAME "upsample_trilinear3d_backward" _upsample_selected)
    if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950"
       AND ("${ASCEND_OP_NAME}" STREQUAL "" OR NOT _upsample_selected EQUAL -1))
        list(APPEND ASCEND_OP_NAME "tests")  # AddOpTestCase 从 arch35 推导 OP_NAME 为 "tests"
        set(CMAKE_CURRENT_SOURCE_DIR_SAVED ${CMAKE_CURRENT_SOURCE_DIR})
        set(CMAKE_CURRENT_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/arch35)
        AddOpTestCase(upsample_trilinear3d_backward "Ascend950PR_9599" "" "${upsample_trilinear3d_backward_tiling_files}")
        set(CMAKE_CURRENT_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR_SAVED})
    endif()
endif()
