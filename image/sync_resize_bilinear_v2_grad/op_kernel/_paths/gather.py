# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""确定性 gather 分支（Deterministic=1；spPath=7 复用）。"""

import pypto_pro.language as pl

from .common import FICTIONAL_EXTENT


# Gather path: per-core output ownership granularity in elements. 32 elements
# is a whole number of 32-byte blocks for the supported y dtype (fp32 128 B),
# which keeps the per-core tile stores 64 B+ aligned for free.
ALIGN_ELEMS = 32

# UB address of the gather path's per-core output staging tile.
OUT_TILE_ADDR = 0x0000


def _gather_decompose(tiling, idx):
    """Map a linear output index to (n, c, h, w)."""
    tmp = idx
    if tiling.isNHWC == 0:
        # NCHW: y[n, c, h, w] at ((n*lenC + c)*lenSrcH + h)*lenSrcW + w
        w = tmp % tiling.lenSrcW
        tmp = tmp // tiling.lenSrcW
        h = tmp % tiling.lenSrcH
        tmp = tmp // tiling.lenSrcH
        c = tmp % tiling.lenC
        n = tmp // tiling.lenC
    else:
        # NHWC: y[n, h, w, c] at ((n*lenSrcH + h)*lenSrcW + w)*lenC + c
        c = tmp % tiling.lenC
        tmp = tmp // tiling.lenC
        w = tmp % tiling.lenSrcW
        tmp = tmp // tiling.lenSrcW
        h = tmp % tiling.lenSrcH
        n = tmp // tiling.lenSrcH
    return n, c, h, w


def _gather_value(grads, tiling, n, c, h, w, gStrideN, gStrideC, gStrideH, gStrideW):
    """Gather one output using exact rational zero-weight tests and compensated FP32 sums.
    Power-of-two scaling protects intermediate sums; zero weights exclude NaN/Inf gradients."""
    lenSrcH = tiling.lenSrcH
    lenSrcW = tiling.lenSrcW
    lenDesH = tiling.lenDesH
    lenDesW = tiling.lenDesW
    numBaseH = tiling.numBaseH
    numStepH = tiling.numStepH
    denH = tiling.denH
    numBaseW = tiling.numBaseW
    numStepW = tiling.numStepW
    denW = tiling.denW

    hDen = h * denH
    wDen = w * denW
    capH = (lenSrcH - 1) * denH
    capW = (lenSrcW - 1) * denW
    invDenH = 1.0 / denH
    invDenW = 1.0 / denW

    stepH = pl.max(numStepH, 1)
    diffH = (h - 1) * denH - numBaseH
    inYStart = pl.max((diffH + stepH) // stepH, 0)

    # W interval (Sync): same closed integer form with the width-crop
    # rational; the first candidate column satisfies numW > (w-1)*denW.
    stepW = pl.max(numStepW, 1)
    diffW = (w - 1) * denW - numBaseW
    inXStart = pl.max((diffW + stepW) // stepW, 0)
    inXStart = inXStart * pl.min(w, 1)
    lastCol = pl.min(pl.max(w - (lenSrcW - 2), 0), 1)
    hEnd = hDen + denH
    wEnd = wDen + denW

    if inXStart >= lenDesW:
        return 0.0

    acc = 0.0
    corr = 0.0
    inY = inYStart
    while inY < lenDesH:
        numH = numBaseH + inY * numStepH
        if numH <= hEnd:
            inX = inXStart
            while inX < lenDesW:
                numW = numBaseW + inX * numStepW
                if lastCol == 1 or numW <= wEnd:
                    cnumH = pl.min(pl.max(numH, 0), capH)
                    cnumW = pl.min(pl.max(numW, 0), capW)
                    distH = pl.max(cnumH - hDen, hDen - cnumH)
                    distW = pl.max(cnumW - wDen, wDen - cnumW)
                    # Skip zero weights before multiplying to avoid 0 * NaN/Inf.
                    if distH < denH and distW < denW:
                        yLerp = (denH - distH) * invDenH
                        xLerp = (denW - distW) * invDenW
                        gIdx = (
                            n * gStrideN
                            + c * gStrideC
                            + inY * gStrideH
                            + inX * gStrideW
                        )
                        term = grads[0, gIdx] * yLerp * xLerp * tiling.overflowInvScale
                        sumTmp = acc + term
                        if sumTmp - sumTmp == 0.0:
                            # Neumaier: form the rounding error before adding
                            # it to corr, so a large term cannot swallow corr.
                            if pl.max(acc, -acc) >= pl.max(term, -term):
                                roundoff = (acc - sumTmp) + term
                            else:
                                roundoff = (term - sumTmp) + acc
                            corr = corr + roundoff
                        acc = sumTmp
                    inX += 1
                else:
                    inX = lenDesW
            inY += 1
        else:
            inY = lenDesH
    return (acc + corr) * tiling.overflowScale


def _gather_path(grads, y, tiling):
    """Deterministic per-output scalar gather."""
    # Keep pl.make_tensor in this body; helper-created views lose pointer bindings.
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

    yTotal = tiling.lenN * tiling.lenC * tiling.lenSrcH * tiling.lenSrcW
    blockNum = pl.get_block_num()
    coreId = pl.get_block_idx()
    totalChunks = (yTotal + ALIGN_ELEMS - 1) // ALIGN_ELEMS
    chunkFactor = totalChunks // blockNum
    chunkTail = totalChunks - chunkFactor * blockNum
    chunkNum = chunkFactor + pl.min(pl.max(chunkTail - coreId, 0), 1)
    chunkStart = coreId * chunkFactor + pl.min(coreId, chunkTail)
    myEnd = chunkStart + chunkNum
    # Empty cores may end at totalChunks but own no output chunk.
    ownsLastChunk = pl.min(chunkNum, 1) * (
        1 - pl.min(pl.max(totalChunks - myEnd, 0), 1)
    )
    fullEnd = myEnd - ownsLastChunk * pl.min(yTotal % ALIGN_ELEMS, 1)

    if tiling.isNHWC == 0:
        # NCHW: y[n, c, h, w] at ((n*lenC + c)*lenSrcH + h)*lenSrcW + w
        gStrideN = tiling.lenC * tiling.lenDesH * tiling.lenDesW
        gStrideC = tiling.lenDesH * tiling.lenDesW
        gStrideH = tiling.lenDesW
        gStrideW = 1
    else:
        # NHWC: y[n, h, w, c] at ((n*lenSrcH + h)*lenSrcW + w)*lenC + c
        gStrideN = tiling.lenDesH * tiling.lenDesW * tiling.lenC
        gStrideH = tiling.lenDesW * tiling.lenC
        gStrideW = tiling.lenC
        gStrideC = 1

    tile_type = pl.TileType(
        shape=[1, ALIGN_ELEMS],
        dtype=y_dtype,  # noqa: F821 (pypto datatype注入的编译期常量)
        target_memory=pl.MemorySpace.Vec,
    )
    out_group = pl.make_tile_group(
        type=tile_type, addrs=OUT_TILE_ADDR, mutex_ids=[0], depth=1
    )
    out_tile = out_group.current()

    with pl.section_vector():
        ch = chunkStart
        while ch < fullEnd:
            base = ch * ALIGN_ELEMS
            for j in pl.range(0, ALIGN_ELEMS, 1):
                n, c, h, w = _gather_decompose(tiling, base + j)
                out_tile[0, j] = _gather_value(
                    grads_tensor,
                    tiling,
                    n,
                    c,
                    h,
                    w,
                    gStrideN,
                    gStrideC,
                    gStrideH,
                    gStrideW,
                )
            pl.store(y_tensor, out_tile, [0, base])
            ch += 1
        # Partial tail chunk (single owner, serial scalar stores — safe).
        if fullEnd < myEnd:
            idx = fullEnd * ALIGN_ELEMS
            while idx < yTotal:
                n, c, h, w = _gather_decompose(tiling, idx)
                y_tensor[0, idx] = _gather_value(
                    grads_tensor,
                    tiling,
                    n,
                    c,
                    h,
                    w,
                    gStrideN,
                    gStrideC,
                    gStrideH,
                    gStrideW,
                )
                idx += 1
