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
 * \file background_replace.cpp
 * \brief BackgroundReplace operator kernel entry.
 */

#include "kernel_operator.h"
#include "vector_scheduler.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;
constexpr int32_t CHANNEL_NUM = 3;
constexpr size_t CACHE_LINE_BYTES = 64;

__aicore__ inline uint8_t FloatToU8RoundEven(float value)
{
    if (value <= 0.0f) {
        return 0;
    }
    if (value >= 255.0f) {
        return 255;
    }
    const int32_t floored = static_cast<int32_t>(value);
    const float frac = value - static_cast<float>(floored);
    if (frac > 0.5f || (frac == 0.5f && (floored & 1) != 0)) {
        return static_cast<uint8_t>(floored + 1);
    }
    return static_cast<uint8_t>(floored);
}

__aicore__ inline float LoadTailAsFloat(GlobalTensor<uint8_t>& gm, size_t pos)
{
    return static_cast<float>(static_cast<int32_t>(gm.GetValue(pos)));
}

__aicore__ inline float LoadTailAsFloat(GlobalTensor<half>& gm, size_t pos)
{
    return static_cast<float>(gm.GetValue(pos));
}

template <typename T1>
__aicore__ inline void FlushOutputRange(GlobalTensor<T1>& outGm, size_t startElem, size_t elemCount)
{
    if (elemCount == 0) {
        return;
    }
    const size_t step = CACHE_LINE_BYTES / sizeof(T1);
    for (size_t off = 0; off < elemCount; off += step) {
        DataCacheCleanAndInvalid<T1, CacheLine::SINGLE_CACHE_LINE>(outGm[startElem + off]);
    }
    const size_t lastElem = startElem + elemCount - 1;
    DataCacheCleanAndInvalid<T1, CacheLine::SINGLE_CACHE_LINE>(outGm[lastElem]);
}

template <typename T1, typename T2>
class KernelBackgroundReplaceC1 {
public:
    __aicore__ inline KernelBackgroundReplaceC1() {}
    __aicore__ inline void Init(GM_ADDR bkg, GM_ADDR src, GM_ADDR mask, GM_ADDR out, GM_ADDR workspace,
                                size_t bufferNum, size_t bufferBytes, size_t gmIdx, size_t gmDataLen)
    {
        (void)workspace;
        if (gmDataLen == 0) {
            return;
        }
        x1Gm.SetGlobalBuffer((__gm__ T1*)bkg + gmIdx, gmDataLen);
        x2Gm.SetGlobalBuffer((__gm__ T1*)src + gmIdx, gmDataLen);
        x3Gm.SetGlobalBuffer((__gm__ T2*)mask + gmIdx, gmDataLen);
        zGm.SetGlobalBuffer((__gm__ T1*)out + gmIdx, gmDataLen);

        if (bufferBytes > 0 && gmDataLen >= (BLOCK_SIZE_BYTES / sizeof(T1))) {
            pipe.InitBuffer(inQueueBkg, bufferNum, bufferBytes);
            pipe.InitBuffer(inQueueSrc, bufferNum, bufferBytes);
            pipe.InitBuffer(outQueuedst, bufferNum, bufferBytes);
            if constexpr (sizeof(T1) == 1) {
                pipe.InitBuffer(calcBufX1, bufferBytes * sizeof(half));
                pipe.InitBuffer(calcBufX2, bufferBytes * sizeof(half));
                pipe.InitBuffer(inQueueMask, bufferNum, bufferBytes * sizeof(half));
            } else {
                pipe.InitBuffer(inQueueMask, bufferNum, bufferBytes);
            }
        }
    }
    __aicore__ inline void CalcForAlign32(size_t idx, size_t len)
    {
        if (len == 0) {
            return;
        }
        // copyIn
        auto bkgLocal = inQueueBkg.AllocTensor<T1>();
        auto srcLocal = inQueueSrc.AllocTensor<T1>();
        auto maskLocal = inQueueMask.AllocTensor<T2>();
        auto dstLocal = outQueuedst.AllocTensor<T1>();
        DataCopy(bkgLocal, x1Gm[idx], len);
        DataCopy(srcLocal, x2Gm[idx], len);
        DataCopy(maskLocal, x3Gm[idx], len);
        inQueueBkg.EnQue(bkgLocal);
        inQueueSrc.EnQue(srcLocal);
        inQueueMask.EnQue(maskLocal);

        // compute
        bkgLocal = inQueueBkg.DeQue<T1>();
        srcLocal = inQueueSrc.DeQue<T1>();
        maskLocal = inQueueMask.DeQue<T2>();

        if constexpr (sizeof(T1) == 1) {
            LocalTensor<half> bkgTmpLocal = calcBufX1.Get<half>();
            LocalTensor<half> srcTmpLocal = calcBufX2.Get<half>();
            Cast(bkgTmpLocal, bkgLocal, RoundMode::CAST_NONE, len);
            Cast(srcTmpLocal, srcLocal, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();

            Mul(srcTmpLocal, srcTmpLocal, maskLocal, len);
            PipeBarrier<PIPE_V>();
            Mul(maskLocal, bkgTmpLocal, maskLocal, len);
            PipeBarrier<PIPE_V>();
            Sub(bkgTmpLocal, bkgTmpLocal, maskLocal, len);
            PipeBarrier<PIPE_V>();
            Add(bkgTmpLocal, bkgTmpLocal, srcTmpLocal, len);
            PipeBarrier<PIPE_V>();

            Cast(dstLocal, bkgTmpLocal, RoundMode::CAST_NONE, len);
        } else {
            Mul(srcLocal, srcLocal, maskLocal, len);
            PipeBarrier<PIPE_V>();
            Mul(maskLocal, bkgLocal, maskLocal, len);
            PipeBarrier<PIPE_V>();
            Sub(bkgLocal, bkgLocal, maskLocal, len);
            PipeBarrier<PIPE_V>();
            Add(dstLocal, bkgLocal, srcLocal, len);
        }

        // CopyOut
        outQueuedst.EnQue(dstLocal);
        inQueueBkg.FreeTensor(bkgLocal);
        inQueueSrc.FreeTensor(srcLocal);
        inQueueMask.FreeTensor(maskLocal);
        dstLocal = outQueuedst.DeQue<T1>();
        DataCopy(zGm[idx], dstLocal, len);
        outQueuedst.FreeTensor(dstLocal);
    }

    __aicore__ inline void CalcForTail(size_t idx, size_t len)
    {
        if (len == 0) {
            return;
        }
        // Ensure prior PIPE_MTE3 DataCopy reaches GM and invalidate any shared 64B DCache line first.
        PipeBarrier<PIPE_ALL>();
        FlushOutputRange(zGm, idx, len);
        for (size_t i = 0; i < len; ++i) {
            const size_t pos = idx + i;
            const float bVal = LoadTailAsFloat(x1Gm, pos);
            const float sVal = LoadTailAsFloat(x2Gm, pos);
            const float mVal = LoadTailAsFloat(x3Gm, pos);
            const float res = bVal - bVal * mVal + sVal * mVal;
            if constexpr (sizeof(T1) == 1) {
                zGm.SetValue(pos, FloatToU8RoundEven(res));
            } else {
                zGm.SetValue(pos, static_cast<T1>(res));
            }
        }
        FlushOutputRange(zGm, idx, len);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueBkg;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueSrc;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueMask;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueuedst;
    TBuf<TPosition::VECCALC> calcBufX1;
    TBuf<TPosition::VECCALC> calcBufX2;
    GlobalTensor<T1> x1Gm;
    GlobalTensor<T1> x2Gm;
    GlobalTensor<T2> x3Gm;
    GlobalTensor<T1> zGm;
};

template <typename T1, typename T2>
class KernelBackgroundReplaceC3 {
public:
    __aicore__ inline KernelBackgroundReplaceC3() {}
    __aicore__ inline void Init(GM_ADDR bkg, GM_ADDR src, GM_ADDR mask, GM_ADDR out, GM_ADDR workspace,
                                size_t bufferNum, size_t bufferBytes, size_t gmIdx, size_t gmDataLen)
    {
        (void)workspace;
        if (gmDataLen == 0) {
            return;
        }
        const size_t c = static_cast<size_t>(CHANNEL_NUM);
        x1Gm.SetGlobalBuffer((__gm__ T1*)bkg + gmIdx * c, gmDataLen * c);
        x2Gm.SetGlobalBuffer((__gm__ T1*)src + gmIdx * c, gmDataLen * c);
        x3Gm.SetGlobalBuffer((__gm__ T2*)mask + gmIdx, gmDataLen);
        zGm.SetGlobalBuffer((__gm__ T1*)out + gmIdx * c, gmDataLen * c);

        if (bufferBytes > 0 && gmDataLen >= (BLOCK_SIZE_BYTES / sizeof(T1))) {
            const size_t bkgBufferBytes = bufferBytes * c; // src
            pipe.InitBuffer(inQueueBkg, bufferNum, bkgBufferBytes);
            pipe.InitBuffer(inQueueSrc, bufferNum, bkgBufferBytes);
            pipe.InitBuffer(outQueuedst, bufferNum, bkgBufferBytes);
            if constexpr (sizeof(T1) == 1) {
                pipe.InitBuffer(calcBufX1, bkgBufferBytes * sizeof(half));
                pipe.InitBuffer(calcBufX2, bkgBufferBytes * sizeof(half));
                // broadcast mask
                pipe.InitBuffer(inQueueMask, bufferNum, bufferBytes * sizeof(half));
                pipe.InitBuffer(calcBufX3, bkgBufferBytes * sizeof(half));
            } else {
                // broadcast mask
                pipe.InitBuffer(inQueueMask, bufferNum, bufferBytes);
                pipe.InitBuffer(calcBufX3, bkgBufferBytes);
            }
        }
    }

    __aicore__ inline void CalcForAlign32(size_t idx, size_t len)
    {
        if (len == 0) {
            return;
        }
        const size_t c = static_cast<size_t>(CHANNEL_NUM);
        const size_t gmOffset = idx * c;
        const size_t srclen = len * c;
        // copyIn
        auto bkgLocal = inQueueBkg.AllocTensor<T1>();
        auto srcLocal = inQueueSrc.AllocTensor<T1>();
        auto maskLocal = inQueueMask.AllocTensor<T2>();

        DataCopy(bkgLocal, x1Gm[gmOffset], srclen);
        DataCopy(srcLocal, x2Gm[gmOffset], srclen);
        DataCopy(maskLocal, x3Gm[idx], len);
        inQueueBkg.EnQue(bkgLocal);
        inQueueSrc.EnQue(srcLocal);
        inQueueMask.EnQue(maskLocal);

        // compute
        bkgLocal = inQueueBkg.DeQue<T1>();
        srcLocal = inQueueSrc.DeQue<T1>();
        maskLocal = inQueueMask.DeQue<T2>();
        const uint32_t dimNum = 2;
        const uint32_t dstShape[dimNum] = {static_cast<uint32_t>(len), static_cast<uint32_t>(CHANNEL_NUM)};
        const uint32_t srcShape[dimNum] = {static_cast<uint32_t>(len), 1};
        LocalTensor<half> maskC3Local = calcBufX3.Get<half>();
        auto dstLocal = outQueuedst.AllocTensor<T1>();
        BroadCast<half, dimNum, 1>(maskC3Local, maskLocal, dstShape, srcShape);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T1) == 1) {
            LocalTensor<half> bkgTmpLocal = calcBufX1.Get<half>();
            LocalTensor<half> srcTmpLocal = calcBufX2.Get<half>();
            Cast(bkgTmpLocal, bkgLocal, RoundMode::CAST_NONE, srclen);
            Cast(srcTmpLocal, srcLocal, RoundMode::CAST_NONE, srclen);
            PipeBarrier<PIPE_V>();

            Mul(srcTmpLocal, srcTmpLocal, maskC3Local, srclen);
            PipeBarrier<PIPE_V>();
            Mul(maskC3Local, bkgTmpLocal, maskC3Local, srclen);
            PipeBarrier<PIPE_V>();
            Sub(bkgTmpLocal, bkgTmpLocal, maskC3Local, srclen);
            PipeBarrier<PIPE_V>();
            Add(bkgTmpLocal, bkgTmpLocal, srcTmpLocal, srclen);
            PipeBarrier<PIPE_V>();

            Cast(dstLocal, bkgTmpLocal, RoundMode::CAST_NONE, srclen);
        } else {
            Mul(srcLocal, srcLocal, maskC3Local, srclen);
            PipeBarrier<PIPE_V>();
            Mul(maskC3Local, bkgLocal, maskC3Local, srclen);
            PipeBarrier<PIPE_V>();
            Sub(bkgLocal, bkgLocal, maskC3Local, srclen);
            PipeBarrier<PIPE_V>();
            Add(dstLocal, bkgLocal, srcLocal, srclen);
        }

        // CopyOut
        outQueuedst.EnQue(dstLocal);
        inQueueBkg.FreeTensor(bkgLocal);
        inQueueSrc.FreeTensor(srcLocal);
        inQueueMask.FreeTensor(maskLocal);
        dstLocal = outQueuedst.DeQue<T1>();
        DataCopy(zGm[gmOffset], dstLocal, srclen);
        outQueuedst.FreeTensor(dstLocal);
    }

    __aicore__ inline void CalcForTail(size_t idx, size_t len)
    {
        if (len == 0) {
            return;
        }
        const size_t c = static_cast<size_t>(CHANNEL_NUM);
        // Ensure prior PIPE_MTE3 DataCopy reaches GM and invalidate any shared 64B DCache line first.
        PipeBarrier<PIPE_ALL>();
        FlushOutputRange(zGm, idx * c, len * c);
        for (size_t i = 0; i < len; ++i) {
            const size_t maskPos = idx + i;
            const float mVal = LoadTailAsFloat(x3Gm, maskPos);
            for (size_t ch = 0; ch < c; ++ch) {
                const size_t pos = maskPos * c + ch;
                const float bVal = LoadTailAsFloat(x1Gm, pos);
                const float sVal = LoadTailAsFloat(x2Gm, pos);
                const float res = bVal - bVal * mVal + sVal * mVal;
                if constexpr (sizeof(T1) == 1) {
                    zGm.SetValue(pos, FloatToU8RoundEven(res));
                } else {
                    zGm.SetValue(pos, static_cast<T1>(res));
                }
            }
        }
        FlushOutputRange(zGm, idx * c, len * c);
    }

protected:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueBkg;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueSrc;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueMask;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueuedst;
    TBuf<TPosition::VECCALC> calcBufX1;
    TBuf<TPosition::VECCALC> calcBufX2;
    TBuf<TPosition::VECCALC> calcBufX3;
    GlobalTensor<T1> x1Gm;
    GlobalTensor<T1> x2Gm;
    GlobalTensor<T2> x3Gm;
    GlobalTensor<T1> zGm;
};

template <typename T1, typename T2>
__aicore__ inline void run_op(GM_ADDR bkg, GM_ADDR src, GM_ADDR mask, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling,
                              float ubVarNum, bool isRGB = false)
{
    GET_TILING_DATA(tilingData, tiling);
    VectorScheduler sch(tilingData.size, GetBlockNum(), BUFFER_NUM, ubVarNum, sizeof(T1));
    if (sch.dataLen == 0) {
        return;
    }
    if (!isRGB) {
        KernelBackgroundReplaceC1<T1, T2> op;
        op.Init(bkg, src, mask, out, workspace, sch.bufferNum, sch.dataBytesPerLoop, sch.startIdx, sch.dataLen);
        sch.run(&op, sch.dataLen);
    } else {
        KernelBackgroundReplaceC3<T1, T2> op;
        op.Init(bkg, src, mask, out, workspace, sch.bufferNum, sch.dataBytesPerLoop, sch.startIdx, sch.dataLen);
        sch.run(&op, sch.dataLen);
    }
}

extern "C" __global__ __aicore__ void background_replace(GM_ADDR bkg, GM_ADDR src, GM_ADDR mask, GM_ADDR out,
                                                         GM_ADDR workspace, GM_ADDR tiling)
{
    if (TILING_KEY_IS(1)) {
        constexpr float ubVarNum = 5;
        run_op<half, half>(bkg, src, mask, out, workspace, tiling, ubVarNum);
    } else if (TILING_KEY_IS(2)) {
        constexpr float ubVarNum = 12;
        run_op<uint8_t, half>(bkg, src, mask, out, workspace, tiling, ubVarNum);
    } else if (TILING_KEY_IS(3)) {
        constexpr float ubVarNum = 100;
        run_op<half, half>(bkg, src, mask, out, workspace, tiling, ubVarNum, true);
    } else if (TILING_KEY_IS(4)) {
        constexpr float ubVarNum = 100;
        run_op<uint8_t, half>(bkg, src, mask, out, workspace, tiling, ubVarNum, true);
    }
}
