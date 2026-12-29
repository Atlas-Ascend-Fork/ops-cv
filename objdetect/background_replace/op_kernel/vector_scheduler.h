/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file vector_scheduler.h
 * \brief 32B-aligned multi-core vector scheduler with exact tail handling.
 */
#ifndef ASCENDC_OPERATOR_VECTOR_SCHEDULER_H
#define ASCENDC_OPERATOR_VECTOR_SCHEDULER_H

#include "kernel_operator.h"
using namespace AscendC;

constexpr size_t UB_SIZE_BYTE = 248 * 1024;
constexpr size_t ALIGN_SIZE_BYTES = 32;
constexpr size_t BLOCK_SIZE_BYTES = 32;

__aicore__ inline size_t UpAlignN(size_t n, size_t N)
{
    if (N == 0) {
        return 0;
    }
    return (n + N - 1) / N * N;
}

__aicore__ inline size_t DownAlignN(size_t n, size_t N)
{
    if (N == 0) {
        return 0;
    }
    return n / N * N;
}

__aicore__ inline size_t UpAlign32(size_t n) { return UpAlignN(n, ALIGN_SIZE_BYTES); }

__aicore__ inline size_t DownAlign32(size_t n) { return DownAlignN(n, ALIGN_SIZE_BYTES); }

class VectorComputer {
public:
    __aicore__ inline VectorComputer(){};

    __aicore__ inline void CalcForAlign32(size_t idx, size_t len) {};
    __aicore__ inline void CalcForTail(size_t idx, size_t len) {};
};

class VectorScheduler {
public:
    __aicore__ inline VectorScheduler(size_t contentLen, size_t numBlocks, size_t bufferNum, float ubVarCount,
                                      size_t sizeofT)
        : ubVarCount(ubVarCount),
          numBlocks(numBlocks),
          bufferNum(bufferNum),
          sizeofT(sizeofT),
          dataLenPer32B(0),
          startIdx(0),
          dataLen(0),
          dataLenPerLoop(0),
          dataBytesPerLoop(0)
    {
        if (this->numBlocks == 0 || this->sizeofT == 0 || this->ubVarCount <= 0.0f || this->bufferNum == 0 ||
            contentLen == 0) {
            return;
        }
        const size_t blockIdx = static_cast<size_t>(GetBlockIdx());
        this->dataLenPer32B = BLOCK_SIZE_BYTES / this->sizeofT;
        if (this->dataLenPer32B == 0) {
            return;
        }

        // L2 tile sizing
        const int64_t maxUbSizeSigned = static_cast<int64_t>(static_cast<float>(static_cast<int64_t>(UB_SIZE_BYTE)) /
                                                             this->ubVarCount /
                                                             static_cast<float>(static_cast<int64_t>(this->bufferNum)));
        const size_t maxUbSizePerVar = maxUbSizeSigned > 0 ? static_cast<size_t>(maxUbSizeSigned) : 0;
        this->dataBytesPerLoop = DownAlign32(maxUbSizePerVar);
        this->dataLenPerLoop = this->dataBytesPerLoop / this->sizeofT;
        if (this->dataLenPerLoop == 0) {
            return;
        }

        // L1 32B-aligned multi-core partition
        const size_t alignedChunks = contentLen / this->dataLenPer32B;
        const size_t tailElems = contentLen % this->dataLenPer32B;
        if (alignedChunks == 0) {
            if (blockIdx == 0) {
                this->startIdx = 0;
                this->dataLen = tailElems;
            }
        } else {
            const size_t activeBlocks = alignedChunks < this->numBlocks ? alignedChunks : this->numBlocks;
            const size_t baseChunks = alignedChunks / activeBlocks;
            const size_t remChunks = alignedChunks % activeBlocks;
            if (blockIdx < activeBlocks) {
                const size_t myChunks = baseChunks + (blockIdx < remChunks ? 1 : 0);
                const size_t chunkStart = (blockIdx < remChunks) ?
                                              (blockIdx * (baseChunks + 1)) :
                                              (remChunks * (baseChunks + 1) + (blockIdx - remChunks) * baseChunks);
                this->startIdx = chunkStart * this->dataLenPer32B;
                this->dataLen = myChunks * this->dataLenPer32B + (blockIdx == activeBlocks - 1 ? tailElems : 0);
            }
        }
    }

    template <class Computer>
    __aicore__ inline void run(Computer* computer, size_t len)
    {
        if (len == 0 || this->dataLenPerLoop == 0 || this->dataLenPer32B == 0) {
            return;
        }
        const size_t loops = len / this->dataLenPerLoop;
        const size_t tailLen = len % this->dataLenPerLoop;
        const size_t tailLenA32 = DownAlignN(tailLen, this->dataLenPer32B);
        const size_t tailLenBackoff = tailLen - tailLenA32;

        size_t idx = 0;
        for (size_t i = 0; i < loops; i++) {
            computer->CalcForAlign32(idx, this->dataLenPerLoop);
            idx += this->dataLenPerLoop;
        }
        if (tailLenA32 > 0) {
            computer->CalcForAlign32(idx, tailLenA32);
            idx += tailLenA32;
        }
        if (tailLenBackoff > 0) {
            computer->CalcForTail(idx, tailLenBackoff);
        }
    }

public:
    float ubVarCount;
    size_t numBlocks;
    size_t bufferNum;

    size_t sizeofT;

    size_t dataLenPer32B;
    // L1
    size_t startIdx;
    size_t dataLen;
    // L2
    size_t dataLenPerLoop;
    size_t dataBytesPerLoop;
};

#endif // ASCENDC_OPERATOR_VECTOR_SCHEDULER_H
