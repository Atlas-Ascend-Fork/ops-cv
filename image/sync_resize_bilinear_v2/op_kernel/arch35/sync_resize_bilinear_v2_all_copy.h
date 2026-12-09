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
 * \file sync_resize_bilinear_v2_all_copy.h
 * \brief sync_resize_bilinear_v2_all_copy
 */
#ifndef SYNC_RESIZE_BILINEAR_V2_ALL_COPY_H
#define SYNC_RESIZE_BILINEAR_V2_ALL_COPY_H

#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "kernel_operator.h"

namespace SyncResizeBilinearV2 {
using namespace AscendC;

template <typename T_DATA, bool SHIFTED = false>
class SyncResizeBilinearV2AllCopy : public SyncResizeBilinearV2Base {
public:
    __aicore__ inline SyncResizeBilinearV2AllCopy(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR size, GM_ADDR y, TPipe* pipe,
                                const SyncResizeBilinearV2TilingData* data);

    __aicore__ inline void Process();

protected:
    __aicore__ inline void CopyIn(int64_t xOffsetInGM, int64_t length);
    __aicore__ inline void CopyInShifted(int64_t offsetInGM, int64_t length);
    __aicore__ inline void CopyInSeg(LocalTensor<uint8_t>& xTensor, int64_t ubPos, int64_t srcElem, int64_t len);
    __aicore__ inline void CopyEdgeFill(LocalTensor<uint8_t>& xTensor, int64_t ubPos, int64_t lineBase,
                                        int64_t startCol, int64_t count, int64_t lineC, int64_t edgeBase);
    __aicore__ inline void CopyHeadViaScratch(LocalTensor<uint8_t>& xTensor, int64_t ubPos, int64_t srcElem,
                                              int64_t len);
    __aicore__ inline void CopyOut(int64_t yOffsetInGM, int64_t length);

    // MTE2 -> Scalar 同步：DataCopyPad 写入 scratch 完成后，才允许标量读取 scratch
    __aicore__ inline void SyncMte2ToS()
    {
        event_t eventId = static_cast<event_t>(this->pipe_->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventId);
        WaitFlag<HardEvent::MTE2_S>(eventId);
    };

    // Scalar -> MTE2 同步：标量读取 scratch 结束后，才允许下一次 DataCopyPad 覆盖 scratch
    __aicore__ inline void SyncSToMte2()
    {
        event_t eventId = static_cast<event_t>(this->pipe_->FetchEventID(HardEvent::S_MTE2));
        SetFlag<HardEvent::S_MTE2>(eventId);
        WaitFlag<HardEvent::S_MTE2>(eventId);
    };

    // Scalar -> MTE3 同步：防护路径存在标量写 UB（S 管线），CopyOut 的 MTE3 读取前需等待其完成
    __aicore__ inline void SyncSToMte3()
    {
        event_t eventId = static_cast<event_t>(this->pipe_->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(eventId);
        WaitFlag<HardEvent::S_MTE3>(eventId);
    };

    const SyncResizeBilinearV2TilingData* tilingData_;

    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> dataQue_;
    TBuf<TPosition::VECCALC> scratchBuf_; // SHIFTED 变体防护路径标量填边的对齐暂存（TBuf 起始恒 32B 对齐）
    int64_t scratchElems_;                // scratch 可容纳元素数（按 T_DATA 计）

    int64_t totalLength_;
    int64_t totalOffset_;
    int64_t ubFactor_;
};

template <typename T_DATA, bool SHIFTED>
__aicore__ inline void SyncResizeBilinearV2AllCopy<T_DATA, SHIFTED>::Init(GM_ADDR x, GM_ADDR size, GM_ADDR y,
                                                                          TPipe* pipe,
                                                                          const SyncResizeBilinearV2TilingData* data)
{
    this->BaseInit(x, size, y, pipe);

    tilingData_ = data;

    int64_t bufferSize = tilingData_->ubCFactor * sizeof(T_DATA);
    this->pipe_->InitBuffer(dataQue_, DB_BUFF_NUM, bufferSize);

    if constexpr (SHIFTED) {
        // 防护路径标量填边所需的对齐 scratch：与 dataQue_（TQueBind 双缓冲）分开单独分配。
        // 容量取 min(一行源行按 32B 对齐的字节数, UB 预算余量)，其中余量 = ubSize - 2 * bufferSize，
        // host 侧 tiling 以 RSV_BLOCK_NUM=8 个 block 预留该余量（生产 tiling 下为 256B），
        // 保证 2 * bufferSize + scratch <= ubSize 不超限。源行超过余量时 scratch 只容纳一个
        // 分片，防护路径按分片循环搬运，功能等价（仅多几次 GM->UB 小搬运）。
        int64_t rowBytes = Ops::Base::CeilAlign<int64_t>(
            tilingData_->lenSrcW * tilingData_->copyLineC * static_cast<int64_t>(sizeof(T_DATA)), ONE_BLOCK_BYTE);
        int64_t budgetBytes = tilingData_->ubSize - 2 * bufferSize;
        int64_t budgetAlign = Ops::Base::FloorAlign<int64_t>(budgetBytes, ONE_BLOCK_BYTE);
        int64_t scratchBytes = Ops::Base::CeilAlign(this->Min(rowBytes, budgetAlign), ONE_BLOCK_BYTE);
        this->pipe_->InitBuffer(scratchBuf_, static_cast<uint32_t>(scratchBytes));
        scratchElems_ = scratchBytes / sizeof(T_DATA);
    }
}

template <typename T_DATA, bool SHIFTED>
__aicore__ inline void SyncResizeBilinearV2AllCopy<T_DATA, SHIFTED>::CopyIn(int64_t xOffsetInGM, int64_t length)
{
    LocalTensor<uint8_t> xTensor = dataQue_.AllocTensor<uint8_t>();

    DataCopyExtParams gm2ubParams;
    gm2ubParams.blockCount = 1;
    gm2ubParams.blockLen = length * sizeof(T_DATA);
    gm2ubParams.srcStride = 0;
    gm2ubParams.dstStride = 0;

    DataCopyPadExtParams<uint8_t> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;

    DataCopyPad(xTensor, xGM_[xOffsetInGM * sizeof(T_DATA)], gm2ubParams, padParams);

    dataQue_.EnQue(xTensor);
}

// 等尺寸窗口平移拷贝：y(n,h,w) = x(n,h,clamp(w + dstStartW - srcStartW, 0, lenSrcW-1))。
// copyLineC: 一条连续 W 行内的通道元素数（NCHW=1，NHWC=lenC），行 = 连续的 outW*copyLineC 元素。
// 契约内场景（本段源区间完全落在源行 [0, lineStride) 内）保持 DataCopyPad 大段拷贝性能路径；
// 窗口平移可能使段头/段尾越过源行边界（shift 为正时段尾越界可越过 GM 后界，shift 为负时段头
// 越界可越过 GM 前界，中间行则读入相邻行造成数据错位），此时走防护路径：与源行 [0, lineStride)
// 求交，交集外部分不读 GM，改用钳位到边缘列（列 0 / 列 lenSrcW-1）的同通道值填充，
// 与 simt 路径边缘钳位语义一致。等尺寸契约（lenDesH == lenSrcH）保证行号合法，
// 行内钳位后所有读取地址必然落在 [0, xTotalElems) 内。
// 对齐约束：DataCopyPad 的 UB 目的起始地址必须 32B 对齐（真机 MTE errcode 80：
// non-atomic instruction address is not aligned）。因此任何进入 CopyInSeg 的目的起点必须恒为
// 32B 对齐：契约内段若 ubPos 非 32B 对齐（如 NCHW、shift=+1 的块内段 ubPos=63），头部
// [ubPos, 对齐后位置) 先经对齐 scratch（TBuf 起始恒 32B 对齐）+ 标量 SetValue 转写（此时头部
// 数据源是 GM 契约内合法地址，无越界，不走钳位），剩余从对齐后的起点整段直搬（GM 源偏移
// 允许任意对齐）；防护路径同样不向任何非对齐 UB 偏移发起 DataCopyPad：越界边缘填充与中段
// 起点的非对齐小头部一律先经对齐 scratch 暂存，再以标量 SetValue 写入目的位置（标量读写无
// 对齐要求）。
template <typename T_DATA, bool SHIFTED>
__aicore__ inline void SyncResizeBilinearV2AllCopy<T_DATA, SHIFTED>::CopyInShifted(int64_t offsetInGM, int64_t length)
{
    LocalTensor<uint8_t> xTensor = dataQue_.AllocTensor<uint8_t>();
    const int64_t lineC = tilingData_->copyLineC;
    const int64_t lineLen = tilingData_->lenDesW * lineC;    // 输出一条 W 行元素数（连续）
    const int64_t lineStride = tilingData_->lenSrcW * lineC; // 输入相邻 W 行元素步长
    const int64_t shift = (tilingData_->dstStartW - tilingData_->srcStartW) * lineC;

    int64_t line = offsetInGM / lineLen;
    int64_t col = offsetInGM - line * lineLen;
    int64_t ubPos = 0; // xTensor 内元素位置
    int64_t remaining = length;
    while (remaining > 0) {
        int64_t segLen = this->Min(remaining, lineLen - col);
        int64_t srcStart = col + shift;     // 本段源区间起点（元素，含）
        int64_t srcEnd = srcStart + segLen; // 本段源区间终点（不含）
        int64_t lineBase = line * lineStride;
        if (srcStart >= 0 && srcEnd <= lineStride) {
            // 契约内：整段落在源行内，保持大段拷贝性能路径。
            // 对齐约束：ubPos 非 32B 对齐（ONE_BLOCK_BYTE / sizeof(T_DATA) 个元素的倍数）时，
            // DataCopyPad GM->UB dst 违反 32B 对齐要求（真机 errcode 80）。先将对齐前的头部
            // [ubPos, alignedPos) 经 scratch 标量转写（头部数据源是 GM 契约内合法地址，非钳位），
            // 剩余 [alignedPos, 段尾) 以 32B 对齐 dst 走 CopyInSeg；ubPos 已对齐时直接整段 CopyInSeg。
            int64_t alignedPos = Ops::Base::CeilAlign<int64_t>(ubPos, ONE_BLOCK_BYTE / sizeof(T_DATA));
            int64_t headCnt = this->Min(alignedPos - ubPos, segLen);
            if (headCnt > 0) {
                CopyHeadViaScratch(xTensor, ubPos, lineBase + srcStart, headCnt);
            }
            if (segLen > headCnt) {
                CopyInSeg(xTensor, ubPos + headCnt, lineBase + srcStart + headCnt, segLen - headCnt);
            }
        } else {
            // 防护路径：越界部分不读，用钳位到边缘列的同通道值填充
            int64_t negCnt = (srcStart < 0) ? this->Min(-srcStart, segLen) : 0;                  // 左越界元素数
            int64_t posCnt = (srcEnd > lineStride) ? this->Min(srcEnd - lineStride, segLen) : 0; // 右越界元素数
            int64_t midLen = segLen - negCnt - posCnt; // 合法中段元素数
            // 合法中段目的地址（元素位置 ubPos + negCnt）向上对齐到 32B（ONE_BLOCK_BYTE /
            // sizeof(T_DATA) 个元素）。对齐前的小头部（0..对齐块-1 个元素，clamp 到中段内）
            // 经 scratch 标量转写；对齐后的剩余中段一次 DataCopyPad 直搬，目的地址恒 32B 对齐。
            int64_t midStart = ubPos + negCnt;
            int64_t midAlign = Ops::Base::CeilAlign<int64_t>(midStart, ONE_BLOCK_BYTE / sizeof(T_DATA));
            int64_t headCnt = this->Min(midAlign - midStart, midLen); // 非对齐小头部元素数
            if (negCnt > 0) {
                // 源列 < 0：钳到列 0，取列 0 的同通道值
                CopyEdgeFill(xTensor, ubPos, lineBase, col, negCnt, lineC, 0);
            }
            if (headCnt > 0) {
                // 中段非对齐小头部：源区间合法且连续，经 scratch 标量转写
                CopyHeadViaScratch(xTensor, midStart, lineBase + col + negCnt + shift, headCnt);
            }
            if (midLen > headCnt) {
                // 对齐后的剩余中段：目的地址 32B 对齐，GM 源偏移任意，整段直搬
                CopyInSeg(xTensor, midStart + headCnt, lineBase + col + negCnt + headCnt + shift, midLen - headCnt);
            }
            if (posCnt > 0) {
                // 源列 >= lenSrcW：钳到最后一列，取最后一列的同通道值
                CopyEdgeFill(xTensor, midStart + midLen, lineBase, col + negCnt + midLen, posCnt, lineC,
                             (tilingData_->lenSrcW - 1) * lineC);
            }
        }
        remaining -= segLen;
        ubPos += segLen;
        ++line;
        col = 0;
    }
    // 防护路径存在标量写 UB（S 管线），CopyOut 的 MTE3 读取前需 S->MTE3 同步
    SyncSToMte3();
    dataQue_.EnQue(xTensor);
}

// 契约内单段拷贝：与原实现完全相同的 DataCopyPad 参数（单块大段、Compact 模式）
template <typename T_DATA, bool SHIFTED>
__aicore__ inline void SyncResizeBilinearV2AllCopy<T_DATA, SHIFTED>::CopyInSeg(LocalTensor<uint8_t>& xTensor,
                                                                               int64_t ubPos, int64_t srcElem,
                                                                               int64_t len)
{
    DataCopyPadExtParams<uint8_t> padParams = {false, 0, 0, 0};
    DataCopyExtParams gm2ubParams;
    gm2ubParams.blockCount = 1;
    gm2ubParams.blockLen = len * sizeof(T_DATA);
    gm2ubParams.srcStride = 0;
    gm2ubParams.dstStride = 0;
    DataCopyPad<uint8_t, PaddingMode::Compact>(xTensor[ubPos * sizeof(T_DATA)], xGM_[srcElem * sizeof(T_DATA)],
                                               gm2ubParams, padParams);
}

// 边缘列填充：UB 区间 [ubPos, ubPos + count)（元素）用 GM 源行的边缘列（元素偏移
// lineBase + edgeBase 起）同通道值填充。输出列钳位到边缘列后通道位保持不变，
// 源通道相位随输出元素以 lineC 为周期循环，首元素通道偏移为 startCol % lineC
// （段头可能不落在列边界上）。
// 对齐约束：目的起始 UB 偏移可能非 32B 对齐（如 NCHW 段首列非 32B 对齐），不能直接向其
// 发起 DataCopyPad；改为先把边缘列（或其分片）用一次对齐 DataCopyPad 读入 scratch
// （dst 为 TBuf 起始，恒 32B 对齐），再以标量 SetValue 写入目的位置。scratch 容纳不下一
// 个整列时（copyLineC 过大）按列内通道段分片循环搬运。
template <typename T_DATA, bool SHIFTED>
__aicore__ inline void SyncResizeBilinearV2AllCopy<T_DATA, SHIFTED>::CopyEdgeFill(LocalTensor<uint8_t>& xTensor,
                                                                                  int64_t ubPos, int64_t lineBase,
                                                                                  int64_t startCol, int64_t count,
                                                                                  int64_t lineC, int64_t edgeBase)
{
    LocalTensor<uint8_t> scratch = scratchBuf_.Get<uint8_t>();
    LocalTensor<T_DATA> yElem = xTensor.ReinterpretCast<T_DATA>();
    LocalTensor<T_DATA> scratchElem = scratchBuf_.Get<T_DATA>();
    DataCopyPadExtParams<uint8_t> padParams = {false, 0, 0, 0};
    int64_t c0 = startCol % lineC; // 首元素通道偏移
    if (lineC <= scratchElems_) {
        // 整列可缓存：一次对齐 DataCopyPad 读入整个边缘列，标量填充全部 count 元素
        DataCopyExtParams gm2ubParams;
        gm2ubParams.blockCount = 1;
        gm2ubParams.blockLen = lineC * sizeof(T_DATA);
        gm2ubParams.srcStride = 0;
        gm2ubParams.dstStride = 0;
        DataCopyPad<uint8_t, PaddingMode::Compact>(scratch, xGM_[(lineBase + edgeBase) * sizeof(T_DATA)], gm2ubParams,
                                                   padParams);
        SyncMte2ToS();
        for (int64_t i = 0; i < count; ++i) {
            yElem.SetValue(static_cast<uint32_t>(ubPos + i),
                           scratchElem.GetValue(static_cast<uint32_t>((c0 + i) % lineC)));
        }
        SyncSToMte2();
    } else {
        // 整列超出 scratch 容量：按输出元素所在的列内通道段分片，逐片读入 scratch 后标量填充
        int64_t done = 0;
        while (done < count) {
            int64_t c = (c0 + done) % lineC;
            int64_t runLen = this->Min(lineC - c, count - done); // 同一输出列内的连续通道段
            int64_t pieceDone = 0;
            while (pieceDone < runLen) {
                int64_t piece = this->Min(scratchElems_, runLen - pieceDone);
                DataCopyExtParams gm2ubParams;
                gm2ubParams.blockCount = 1;
                gm2ubParams.blockLen = piece * sizeof(T_DATA);
                gm2ubParams.srcStride = 0;
                gm2ubParams.dstStride = 0;
                DataCopyPad<uint8_t, PaddingMode::Compact>(
                    scratch, xGM_[(lineBase + edgeBase + c + pieceDone) * sizeof(T_DATA)], gm2ubParams, padParams);
                SyncMte2ToS();
                for (int64_t k = 0; k < piece; ++k) {
                    yElem.SetValue(static_cast<uint32_t>(ubPos + done + pieceDone + k),
                                   scratchElem.GetValue(static_cast<uint32_t>(k)));
                }
                SyncSToMte2();
                pieceDone += piece;
            }
            done += runLen;
        }
    }
}

// 中段非对齐小头部转写：GM 源区间 [srcElem, srcElem + len) 合法且连续，len 小于一个 32B
// 对齐块（ONE_BLOCK_BYTE / sizeof(T_DATA) 个元素）。先用对齐 DataCopyPad 读入 scratch
// （dst 为 TBuf 起始，恒 32B 对齐），再标量 SetValue 写入 UB 目的 [ubPos, ubPos + len)
// （标量读写无对齐要求）。
template <typename T_DATA, bool SHIFTED>
__aicore__ inline void SyncResizeBilinearV2AllCopy<T_DATA, SHIFTED>::CopyHeadViaScratch(LocalTensor<uint8_t>& xTensor,
                                                                                        int64_t ubPos, int64_t srcElem,
                                                                                        int64_t len)
{
    LocalTensor<uint8_t> scratch = scratchBuf_.Get<uint8_t>();
    LocalTensor<T_DATA> yElem = xTensor.ReinterpretCast<T_DATA>();
    LocalTensor<T_DATA> scratchElem = scratchBuf_.Get<T_DATA>();
    DataCopyPadExtParams<uint8_t> padParams = {false, 0, 0, 0};

    DataCopyExtParams gm2ubParams;
    gm2ubParams.blockCount = 1;
    gm2ubParams.blockLen = len * sizeof(T_DATA);
    gm2ubParams.srcStride = 0;
    gm2ubParams.dstStride = 0;
    DataCopyPad<uint8_t, PaddingMode::Compact>(scratch, xGM_[srcElem * sizeof(T_DATA)], gm2ubParams, padParams);
    SyncMte2ToS();
    for (int64_t i = 0; i < len; ++i) {
        yElem.SetValue(static_cast<uint32_t>(ubPos + i), scratchElem.GetValue(static_cast<uint32_t>(i)));
    }
    SyncSToMte2();
}

template <typename T_DATA, bool SHIFTED>
__aicore__ inline void SyncResizeBilinearV2AllCopy<T_DATA, SHIFTED>::CopyOut(int64_t yOffsetInGM, int64_t length)
{
    LocalTensor<uint8_t> yTensor = dataQue_.DeQue<uint8_t>();

    DataCopyExtParams ub2gmParams;
    ub2gmParams.blockCount = 1;
    ub2gmParams.blockLen = length * sizeof(T_DATA);
    ub2gmParams.srcStride = 0;
    ub2gmParams.dstStride = 0;
    DataCopyPad(yGM_[yOffsetInGM * sizeof(T_DATA)], yTensor, ub2gmParams);

    dataQue_.FreeTensor(yTensor);
}

template <typename T_DATA, bool SHIFTED>
__aicore__ inline void SyncResizeBilinearV2AllCopy<T_DATA, SHIFTED>::Process()
{
    int64_t blockIdx = GetBlockIdx();

    if (blockIdx >= tilingData_->realCoreNum) {
        return;
    }

    totalLength_ = tilingData_->splitBlockFactor;
    if (blockIdx < tilingData_->splitBlockTailFactor) {
        totalLength_ += 1;
        totalOffset_ = blockIdx * totalLength_;
    } else {
        totalOffset_ = blockIdx * totalLength_ + tilingData_->splitBlockTailFactor;
    }

    ubFactor_ = tilingData_->ubCFactor;

    for (int64_t loop = 0; loop < totalLength_; loop += ubFactor_) {
        int64_t length = this->Min(ubFactor_, totalLength_ - loop);
        int64_t offset = totalOffset_ + loop;

        if constexpr (SHIFTED) {
            CopyInShifted(offset, length);
        } else {
            CopyIn(offset, length);
        }
        CopyOut(offset, length);
    }
}

} // namespace SyncResizeBilinearV2

#endif // SYNC_RESIZE_BILINEAR_V2_ALL_COPY_H
