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
 * \file iou3d_tiling_key.h
 * \brief Iou3D TilingKey（arch35）
 *
 * 0 = 原 RegBase 向量实现（小/中 shape）
 * 1 = SIMT 多线程实现（大 shape，Host 按 totalPairs 选择）
 */

#ifndef IOU3D_TILING_KEY_H_
#define IOU3D_TILING_KEY_H_

#define IOU3D_TILING_KEY_REG 0U
#define IOU3D_TILING_KEY_SIMT 1U

// SIMT 分支启用阈值：B*N*K。小 shape 下 RegBase 的向量 Sin/Cos + Sort32 更划算，
// 大 shape 下每线程独立计算一对的 SIMT 路径能避免逐对标量几何成为瓶颈。
#define IOU3D_SIMT_MIN_PAIRS 1024U

// SIMT 执行模型需要从 UB 中预留的栈空间（与当前 SIMT 实现一致）。
#define IOU3D_SIMT_STACK_BYTES 32768U

#endif // IOU3D_TILING_KEY_H_
