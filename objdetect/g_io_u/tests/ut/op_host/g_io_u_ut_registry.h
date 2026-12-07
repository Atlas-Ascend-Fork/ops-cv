/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CV_OBJDETECT_G_IO_U_TESTS_UT_OP_HOST_G_IO_U_UT_REGISTRY_H
#define OPS_CV_OBJDETECT_G_IO_U_TESTS_UT_OP_HOST_G_IO_U_UT_REGISTRY_H

#include <dlfcn.h>
#include <cstdlib>
#include <string>
#include <gtest/gtest.h>
#include "base/registry/op_impl_space_registry_v2.h"

inline std::string DescribeGIoUImplUnavailable()
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    if (spaceRegistry != nullptr && spaceRegistry->GetOpImpl("GIoU") != nullptr) {
        return "";
    }
    const char* buildPath = std::getenv("BUILD_PATH");
    if (buildPath == nullptr) {
        return "GIoU impl is not registered and BUILD_PATH is not set";
    }
    std::string soPath = std::string(buildPath) + "/tests/ut/op_host/libophost_cv_ut.so";
    if (dlopen(soPath.c_str(), RTLD_NOW | RTLD_GLOBAL) == nullptr) {
        return "GIoU impl is not registered; dlopen " + soPath + " failed: " + dlerror();
    }
    return "GIoU impl is not registered though " + soPath + " loads";
}

#endif
