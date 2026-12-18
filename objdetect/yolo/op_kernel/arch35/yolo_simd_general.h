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
 * \file yolo_simd_general.h
 * \brief General AscendC (AIV) vector path for the Yolo operator.
 *
 * Unlike the frozen-geometry channel-permute path, this path covers every supported
 * scenario of the operator contract:
 *   - all yolo modes (MODE_1/2/3/4)
 *   - float16 and float32
 *   - arbitrary N / boxes / classes / H / W and dynamic shapes
 *
 * Layout facts used here (float/half element offsets):
 *   C = boxes * (5 + classes), L = boxes * H * W
 *   input plane for (n, coef) starts at  (n * (5 + classes) + coef) * L  and is contiguous
 *   in the flattened point coordinate p = b * HW + hw.
 * Because of that, a contiguous block of points [p0, p0 + len) is contiguous in every
 * input plane, and the obj / per-class output planes are also contiguous in p. Only the
 * coord output needs per-box rows because its row stride is ceilHW instead of HW.
 *
 * Work is partitioned by flattened point blocks of YOLO_SIMD_BLOCK points. Each core owns
 * a contiguous range of blocks; coords are emitted per box segment inside a block, and the
 * aligned output padding tails are zeroed by the block that contains the last real element.
 */

#ifndef YOLO_SIMD_GENERAL_H_
#define YOLO_SIMD_GENERAL_H_

#include <type_traits>

#include "kernel_operator.h"
#include "yolo_tiling_data.h"
#include "yolo_simt.h"

namespace NsYoloSimd {

using namespace AscendC;

template <typename T, int YOLO_MODE>
class KernelGeneral {
public:
    __aicore__ inline KernelGeneral(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR coord, GM_ADDR obj, GM_ADDR cls, const YoloTilingData* tiling)
    {
        N_ = tiling->N;
        boxes_ = tiling->boxes;
        classes_ = tiling->classes;
        HW_ = tiling->HW;
        ceilHW_ = tiling->ceilHW;
        ceilBoxesHw_ = tiling->ceilBoxesHw;
        units_ = 5 + classes_;
        L_ = static_cast<int64_t>(boxes_) * HW_;

        xGm_.SetGlobalBuffer((__gm__ T*)x);
        coordGm_.SetGlobalBuffer((__gm__ T*)coord);
        objGm_.SetGlobalBuffer((__gm__ T*)obj);
        clsGm_.SetGlobalBuffer((__gm__ T*)cls);

        constexpr uint32_t block = static_cast<uint32_t>(YOLO_SIMD_BLOCK);
        pipe_->InitBuffer(inQue_, 2, block * sizeof(T));
        pipe_->InitBuffer(outQue_, 2, block * sizeof(T));
        pipe_->InitBuffer(f0Buf_, block * sizeof(float));
        pipe_->InitBuffer(f1Buf_, block * sizeof(float));
        pipe_->InitBuffer(f2Buf_, block * sizeof(float));
        pipe_->InitBuffer(f3Buf_, block * sizeof(float));
        pipe_->InitBuffer(onesBuf_, block * sizeof(float));
        pipe_->InitBuffer(zeroBuf_, block * sizeof(float));

        f0_ = f0Buf_.Get<float>();
        f1_ = f1Buf_.Get<float>();
        f2_ = f2Buf_.Get<float>();
        f3_ = f3Buf_.Get<float>();
        ones_ = onesBuf_.Get<float>();
        zero_ = zeroBuf_.Get<float>();
        Duplicate(ones_, 1.0f, static_cast<int32_t>(block));
        Duplicate(zero_, 0.0f, static_cast<int32_t>(block));
    }

    __aicore__ inline void Process()
    {
        const int32_t block = YOLO_SIMD_BLOCK;
        const int64_t blocksPerImg = L_ / block + ((L_ % block) != 0 ? 1 : 0);
        const int64_t totalBlocks = static_cast<int64_t>(N_) * blocksPerImg;

        const uint32_t core = GetBlockIdx();
        const uint32_t coreNum = GetBlockNum();
        const int64_t perCore = totalBlocks / static_cast<int64_t>(coreNum);
        const int64_t remainder = totalBlocks % static_cast<int64_t>(coreNum);
        int64_t start = static_cast<int64_t>(core) * perCore +
                        (static_cast<int64_t>(core) < remainder ? static_cast<int64_t>(core) : remainder);
        const int64_t count = perCore + (static_cast<int64_t>(core) < remainder ? 1 : 0);

        for (int64_t i = 0; i < count; ++i) {
            const int64_t idx = start + i;
            const int32_t n = static_cast<int32_t>(idx / blocksPerImg);
            const int64_t bi = idx % blocksPerImg;
            const int64_t p0 = bi * block;
            const int64_t left = L_ - p0;
            const uint32_t len = static_cast<uint32_t>(left < block ? left : block);

            ProcessCoordBlock(n, p0, len);
            ProcessObjClsBlock(n, p0, len);

            if (p0 + len == L_) {
                ZeroObjClsTail(n);
            }
        }
    }

private:
    // ---------------------------------------------------------------- plane helpers
    __aicore__ inline int64_t PlaneOff(int32_t n, int32_t coef) const
    {
        return (static_cast<int64_t>(n) * units_ + coef) * L_;
    }
    __aicore__ inline int64_t ObjOutOff(int32_t n) const { return static_cast<int64_t>(n) * ceilBoxesHw_; }
    __aicore__ inline int64_t ClsOutOff(int32_t n, int32_t k) const
    {
        return (static_cast<int64_t>(n) * classes_ + k) * ceilBoxesHw_;
    }
    __aicore__ inline int64_t CoordOutOff(int32_t n, int32_t cidx, int32_t b) const
    {
        return (static_cast<int64_t>(n) * 4 * boxes_ + static_cast<int64_t>(cidx) * boxes_ + b) * ceilHW_;
    }

    // ---------------------------------------------------------------- data movement
    __aicore__ inline void LoadF(const GlobalTensor<T>& g, int64_t off, int32_t len, LocalTensor<float>& dst)
    {
        LocalTensor<T> inT = inQue_.AllocTensor<T>();
        DataCopyPad(inT, g[off], DataCopyExtParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0},
                    DataCopyPadExtParams<T>{false, 0, 0, 0});
        inQue_.EnQue(inT);
        inT = inQue_.DeQue<T>();
        if constexpr (std::is_same<T, float>::value) {
            Adds(dst, inT, 0.0f, len);
        } else {
            Cast(dst, inT, RoundMode::CAST_NONE, len);
        }
        inQue_.FreeTensor(inT);
    }

    __aicore__ inline void EmitF(const GlobalTensor<T>& g, int64_t off, const LocalTensor<float>& src, int32_t len)
    {
        LocalTensor<T> outT = outQue_.AllocTensor<T>();
        if constexpr (std::is_same<T, float>::value) {
            Adds(outT, src, 0.0f, len);
        } else {
            // The vector Cast preserves fp16 subnormals on this target (verified: outputs in
            // [2^-24, 2^-14) match numpy fp16 rounding, none flushed); no bit-pattern fix needed.
            Cast(outT, src, RoundMode::CAST_RINT, len);
        }
        outQue_.EnQue(outT);
        outT = outQue_.DeQue<T>();
        DataCopyPad(g[off], outT, DataCopyExtParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0});
        outQue_.FreeTensor(outT);
    }

    __aicore__ inline void SigmoidF(const LocalTensor<float>& buf, int32_t len)
    {
        Muls(f1_, buf, -1.0f, len);
        Exp(f1_, f1_, len);
        Adds(f1_, f1_, 1.0f, len);
        Div(buf, ones_, f1_, len);
    }

    // ---------------------------------------------------------------- coords
    __aicore__ inline void ProcessCoordBlock(int32_t n, int64_t p0, uint32_t len)
    {
        const int64_t end = p0 + len;
        int64_t p = p0;
        while (p < end) {
            const int32_t b = static_cast<int32_t>(p / HW_);
            const int64_t hw0 = p % HW_;
            const int64_t rowLeft = HW_ - hw0;
            const int64_t segLeft = end - p;
            const uint32_t take = static_cast<uint32_t>(rowLeft < segLeft ? rowLeft : segLeft);

            for (int32_t c = 0; c < 4; ++c) {
                int32_t cidx = (c == 2) ? 3 : ((c == 3) ? 2 : c);
                const int64_t srcOff = PlaneOff(n, c) + p;
                const int64_t dstOff = CoordOutOff(n, cidx, b) + hw0;
                LoadF(xGm_, srcOff, static_cast<int32_t>(take), f0_);
                if (c < 2) {
                    SigmoidF(f0_, static_cast<int32_t>(take));
                }
                EmitF(coordGm_, dstOff, f0_, static_cast<int32_t>(take));
            }

            if (hw0 + take == HW_) {
                const int32_t pad = static_cast<int32_t>(ceilHW_ - HW_);
                if (pad > 0) {
                    for (int32_t c = 0; c < 4; ++c) {
                        int32_t cidx = (c == 2) ? 3 : ((c == 3) ? 2 : c);
                        EmitF(coordGm_, CoordOutOff(n, cidx, b) + HW_, zero_, pad);
                    }
                }
            }
            p += take;
        }
    }

    // ---------------------------------------------------------------- obj / classes
    __aicore__ inline void ProcessObjClsBlock(int32_t n, int64_t p0, uint32_t len)
    {
        const int32_t l32 = static_cast<int32_t>(len);
        const int64_t objPlane = PlaneOff(n, 4);
        const int64_t clsPlane0 = PlaneOff(n, 5);

        if constexpr (YOLO_MODE == YOLO_MODE_1 || YOLO_MODE == YOLO_MODE_3) {
            LoadF(xGm_, objPlane + p0, l32, f0_);
            if constexpr (YOLO_MODE == YOLO_MODE_1) {
                SigmoidF(f0_, l32);
            }
            EmitF(objGm_, ObjOutOff(n) + p0, f0_, l32);

            for (int32_t k = 0; k < classes_; ++k) {
                LoadF(xGm_, clsPlane0 + static_cast<int64_t>(k) * L_ + p0, l32, f0_);
                SigmoidF(f0_, l32);
                EmitF(clsGm_, ClsOutOff(n, k) + p0, f0_, l32);
            }
        } else if constexpr (YOLO_MODE == YOLO_MODE_2) {
            LoadF(xGm_, objPlane + p0, l32, f0_);
            SigmoidF(f0_, l32);
            EmitF(objGm_, ObjOutOff(n) + p0, f0_, l32);
            SoftmaxClasses(n, p0, l32, false);
        } else {
            SoftmaxClasses(n, p0, l32, true);
        }
    }

    // 3-pass softmax over the class axis for a contiguous point block. includeObj folds
    // obj in as the extra leading element (MODE_4); otherwise obj is sigmoid (MODE_2).
    // Summation order is ascending k, matching the legacy SIMT implementation.
    __aicore__ inline void SoftmaxClasses(int32_t n, int64_t p0, int32_t len, bool includeObj)
    {
        const int64_t objPlane = PlaneOff(n, 4);
        const int64_t clsPlane0 = PlaneOff(n, 5);

        // Pass 1: max
        int32_t k = 0;
        if (includeObj) {
            LoadF(xGm_, objPlane + p0, len, f0_);
            Adds(f2_, f0_, 0.0f, len);
        } else {
            LoadF(xGm_, clsPlane0 + p0, len, f0_);
            Adds(f2_, f0_, 0.0f, len);
            k = 1;
        }
        for (; k < classes_; ++k) {
            LoadF(xGm_, clsPlane0 + static_cast<int64_t>(k) * L_ + p0, len, f0_);
            Max(f2_, f2_, f0_, len);
        }

        // Pass 2: exp(x - max) + sum
        k = 0;
        if (includeObj) {
            LoadF(xGm_, objPlane + p0, len, f0_);
            Sub(f0_, f0_, f2_, len);
            Exp(f0_, f0_, len);
            Adds(f3_, f0_, 0.0f, len);
        } else {
            LoadF(xGm_, clsPlane0 + p0, len, f0_);
            Sub(f0_, f0_, f2_, len);
            Exp(f0_, f0_, len);
            Adds(f3_, f0_, 0.0f, len);
            k = 1;
        }
        for (; k < classes_; ++k) {
            LoadF(xGm_, clsPlane0 + static_cast<int64_t>(k) * L_ + p0, len, f0_);
            Sub(f0_, f0_, f2_, len);
            Exp(f0_, f0_, len);
            Add(f3_, f3_, f0_, len);
        }

        // Pass 3: normalize and write
        Div(f1_, ones_, f3_, len);
        if (includeObj) {
            LoadF(xGm_, objPlane + p0, len, f0_);
            Sub(f0_, f0_, f2_, len);
            Exp(f0_, f0_, len);
            Mul(f0_, f0_, f1_, len);
            EmitF(objGm_, ObjOutOff(n) + p0, f0_, len);
        }
        for (int32_t j = 0; j < classes_; ++j) {
            LoadF(xGm_, clsPlane0 + static_cast<int64_t>(j) * L_ + p0, len, f0_);
            Sub(f0_, f0_, f2_, len);
            Exp(f0_, f0_, len);
            Mul(f0_, f0_, f1_, len);
            EmitF(clsGm_, ClsOutOff(n, j) + p0, f0_, len);
        }
    }

    __aicore__ inline void ZeroObjClsTail(int32_t n)
    {
        const int32_t pad = static_cast<int32_t>(ceilBoxesHw_ - L_);
        if (pad <= 0) {
            return;
        }
        EmitF(objGm_, ObjOutOff(n) + L_, zero_, pad);
        for (int32_t k = 0; k < classes_; ++k) {
            EmitF(clsGm_, ClsOutOff(n, k) + L_, zero_, pad);
        }
    }

    TPipe* pipe_;
    int32_t N_ = 0;
    int32_t boxes_ = 0;
    int32_t classes_ = 0;
    int32_t units_ = 0;
    int64_t HW_ = 0;
    int64_t L_ = 0;
    int64_t ceilHW_ = 0;
    int64_t ceilBoxesHw_ = 0;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> coordGm_;
    GlobalTensor<T> objGm_;
    GlobalTensor<T> clsGm_;

    TQue<TPosition::VECIN, 2> inQue_;
    TQue<TPosition::VECOUT, 2> outQue_;
    TBuf<TPosition::VECCALC> f0Buf_;
    TBuf<TPosition::VECCALC> f1Buf_;
    TBuf<TPosition::VECCALC> f2Buf_;
    TBuf<TPosition::VECCALC> f3Buf_;
    TBuf<TPosition::VECCALC> onesBuf_;
    TBuf<TPosition::VECCALC> zeroBuf_;
    LocalTensor<float> f0_;
    LocalTensor<float> f1_;
    LocalTensor<float> f2_;
    LocalTensor<float> f3_;
    LocalTensor<float> ones_;
    LocalTensor<float> zero_;
};

template <typename T, int YOLO_MODE>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR coord_data, GM_ADDR obj_prob, GM_ADDR classes_prob,
                               const YoloTilingData* tilingData)
{
#if __NPU_ARCH__ == 3510
    TPipe pipe;
    KernelGeneral<T, YOLO_MODE> op(&pipe);
    op.Init(x, coord_data, obj_prob, classes_prob, tilingData);
    op.Process();
#else
    NsYolo::Process<T, YOLO_MODE>(x, coord_data, obj_prob, classes_prob, tilingData);
#endif
}

} // namespace NsYoloSimd

#endif // YOLO_SIMD_GENERAL_H_
