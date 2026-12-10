# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Form-W：H 完全坍缩 + 宽 W 上采样（NHWC，C>1）。"""

import pypto_pro.language as pl

from .common import (
    FICTIONAL_EXTENT,
    SP_ADDR_HBIG,
    SP_ADDR_HOUT,
    SP_ADDR_HROW,
    SP_ADDR_HS,
    _sp_tile,
)


def _sparse_hw_path(grads, y, tiling):
    """Form-W: reuse the H-weighted sum across output columns in NHWC.
    Each core owns aligned column groups; rational zero-weight tests match gather."""
    HS_LANES = 128
    grads_tensor = pl.make_tensor(
        grads,
        [1, FICTIONAL_EXTENT],
        [FICTIONAL_EXTENT, 1],
        dtype=grads_dtype,  # noqa: F821 (datatype injected by the JIT)
    )
    y_tensor = pl.make_tensor(
        y,
        [1, FICTIONAL_EXTENT],
        [FICTIONAL_EXTENT, 1],
        dtype=y_dtype,  # noqa: F821 (datatype injected by the JIT)
    )
    lenN = tiling.lenN
    lenC = tiling.lenC
    gradsH = tiling.lenDesH
    gradsW = tiling.lenDesW
    outH = tiling.lenSrcH
    outW = tiling.lenSrcW
    numBaseH = tiling.numBaseH
    numStepH = tiling.numStepH
    denH = tiling.denH
    numBaseW = tiling.numBaseW
    numStepW = tiling.numStepW
    denW = tiling.denW
    invDenH = 1.0 / denH
    invDenW = 1.0 / denW
    invScale = tiling.overflowInvScale
    scale = tiling.overflowScale
    capH = (outH - 1) * denH
    capW = (outW - 1) * denW
    gW = gradsW * lenC
    gradsTotal = lenN * gradsH * gW
    blockNum = pl.get_block_num()
    coreId = pl.get_block_idx()
    segs = pl.max(blockNum // pl.max(lenN, 1), 1)
    n = coreId // segs
    seg = coreId - n * segs

    hsum = _sp_tile([1, HS_LANES], pl.DT_FP32, SP_ADDR_HS, [8])
    rowT = _sp_tile([1, HS_LANES], pl.DT_FP32, SP_ADDR_HROW, [9])
    bigWin = _sp_tile([1, HS_LANES + 8], pl.DT_FP32, SP_ADDR_HBIG, [10])
    outT = _sp_tile([1, 32], y_dtype, SP_ADDR_HOUT, [11])  # noqa: F821

    with pl.section_vector():
        if n < lenN:
            # ---- H-weighted lane vector over (iw, c) ----
            pl.expands(hsum, 0.0)
            stepH = pl.max(numStepH, 1)
            inYStart = pl.max(((0 - 1) * denH - numBaseH + stepH) // stepH, 0)
            hEnd = denH
            inY = inYStart
            while inY < gradsH:
                numH = numBaseH + inY * numStepH
                if numH <= hEnd:
                    cnumH = pl.min(pl.max(numH, 0), capH)
                    distH = pl.max(cnumH, -cnumH)
                    if distH < denH:
                        off = (n * gradsH + inY) * gW
                        astart = (off // 8) * 8
                        pl.set_validshape(
                            bigWin, [1, pl.min(HS_LANES + 8, gradsTotal - astart)]
                        )
                        pl.load(bigWin, grads_tensor, [0, astart])
                        pl.move(rowT, bigWin, [0, off - astart])
                        pl.axpy(hsum, rowT, (denH - distH) * invDenH * invScale)
                inY += 1
            # ---- W taps per owned output column ----
            chunk = ((outW + segs - 1) // segs + 7) // 8 * 8
            wLo = seg * chunk
            wHi = pl.min(outW, wLo + chunk)
            stepW = pl.max(numStepW, 1)
            # 8 个输出列 = 32 元素（lenC==4）一块，单核独占且 32 B/128 B 对齐：
            # 值先在寄存器 tile 里累加，再整块 store 一次（避免逐 tap 的 GM 读改写）。
            g = wLo
            while g < wHi:
                gHi = pl.min(g + 8, wHi)
                pl.expands(outT, 0.0)
                w = g
                while w < gHi:
                    wDen = w * denW
                    inXStart = pl.max(((w - 1) * denW - numBaseW + stepW) // stepW, 0)
                    inXStart = inXStart * pl.min(w, 1)
                    lastCol = pl.min(pl.max(w - (gradsW - 2), 0), 1)
                    wEnd = wDen + denW
                    lane = (w - g) * lenC
                    inX = inXStart
                    while inX < gradsW:
                        numW = numBaseW + inX * numStepW
                        if lastCol == 1 or numW <= wEnd:
                            cnumW = pl.min(pl.max(numW, 0), capW)
                            distW = pl.max(cnumW - wDen, wDen - cnumW)
                            if distW < denW:
                                xLerp = (denW - distW) * invDenW
                                c = 0
                                while c < lenC:
                                    pl.setval(
                                        outT,
                                        lane + c,
                                        pl.getval(outT, lane + c)
                                        + xLerp * pl.getval(hsum, inX * lenC + c),
                                    )
                                    c += 1
                        inX += 1
                    w += 1
                pl.muls(outT, outT, scale)
                if g + 8 <= wHi:
                    pl.store(y_tensor, outT, [0, (n * outW + g) * lenC])
                else:
                    w = g
                    while w < gHi:
                        c = 0
                        while c < lenC:
                            y_tensor[0, (n * outW + w) * lenC + c] = pl.getval(
                                outT, (w - g) * lenC + c
                            )
                            c += 1
                        w += 1
                g += 8
