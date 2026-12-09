/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file sync_resize_bilinear_v2_base.h
 * \brief sync_resize_bilinear_v2_base
 */
#ifndef SYNC_RESIZE_BILINEAR_V2_BASE_H
#define SYNC_RESIZE_BILINEAR_V2_BASE_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"

namespace SyncResizeBilinearV2 {
using namespace AscendC;

constexpr int64_t ONE_BLOCK_BYTE = 32;
// 双缓冲块数：TQue/TQueBind 的 InitBuffer 第二参数，与 host 侧 DB_BUFF_NUM 语义一致
constexpr int32_t DB_BUFF_NUM = 2;
constexpr int64_t DIMS_THREE = 3;
constexpr int64_t DIMS_FOUR = 4;
constexpr int32_t MAX_DIM_NUM = 5;
constexpr float HALF_PIXEL = 0.5f;
constexpr int32_t THREAD_NUM = 1024;
constexpr int32_t THREAD_NUM_MIDDLE = 512;
constexpr int32_t SIMT_SCENE_ALL_COPY = 1;
constexpr int32_t SIMT_SCENE_INPUT_ONE = 2;
constexpr int32_t SIMT_SCENE_OUTPUT_ONE = 3;

class SyncResizeBilinearV2Base {
public:
    __aicore__ inline SyncResizeBilinearV2Base(){};

    __aicore__ inline void BaseInit(GM_ADDR x, GM_ADDR size, GM_ADDR y, TPipe* pipe)
    {
        this->pipe_ = pipe;

        this->xGM_.SetGlobalBuffer((__gm__ uint8_t*)x);
        this->yGM_.SetGlobalBuffer((__gm__ uint8_t*)y);
    };

protected:
    /*
     * Ceil operation: standard round-up, exact integers stay unchanged
     * （原实现 trunc(x)+1 对整值多加 1；trunc 即 floor 对正数成立，加整值判断即为标准 ceil，
     * 设备侧不可用 floorf，用整值比较实现）
     */
    __aicore__ inline int64_t Ceil(float x)
    {
        int64_t t = static_cast<int64_t>(x);
        return t + ((x > static_cast<float>(t)) ? 1 : 0);
    }

    /*
     * Floor operation
     */
    __aicore__ inline int64_t Floor(float x) { return static_cast<int64_t>(x); }

    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return (a < b) ? a : b; }

protected:
    TPipe* pipe_;

    GlobalTensor<uint8_t> xGM_;
    GlobalTensor<uint8_t> yGM_;
};

} // namespace SyncResizeBilinearV2
#endif // SYNC_RESIZE_BILINEAR_V2_BASE_H
