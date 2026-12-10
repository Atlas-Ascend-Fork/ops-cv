# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""稀疏 H 的窄输出形态：Form-Z（lenSrcW==1 单输出列）与 Form-T（lenDesW==1
单 grads 列），均以 [8,128] tile 承载并逐 8 行 / 32 元素块写回。"""

import pypto_pro.language as pl

from .common import (
    FICTIONAL_EXTENT,
    SP_2D_MUTEX_T,
    SP_2D_MUTEX_Z,
    SP_ADDR_2D,
    SP_ADDR_MASK,
    SP_ADDR_MASK_Z2,
    SP_ADDR_OUT,
    SP_ADDR_OUT8,
    SP_ADDR_YC,
    SP_G8,
    SP_LANES,
    _h_tent_pre,
    _sep_row_decomp,
    _sp_group,
    _sp_h_active,
    _sp_tile,
)


def _sparse_h_path_z(grads, y, tiling):
    """Form-Z: single output column; sum grads columns before the H contraction.
    Mask lanes outside the row and emit groups of 8 rows (32 B)."""
    grads2d = pl.make_tensor(
        grads,
        [FICTIONAL_EXTENT, SP_LANES],
        [SP_LANES, 1],
        dtype=grads_dtype,  # noqa: F821 (datatype injected by the JIT)
    )
    # 1D view for the scalar tail lanes (a 2D partial-row transfer is not
    # usable, see the load comment below).
    grads1d = pl.make_tensor(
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

    wExt = tiling.wExt
    rowsTotal = tiling.rowsTotal
    invScale = tiling.overflowInvScale
    scale = tiling.overflowScale
    gradsTotal = tiling.lenN * tiling.lenC * tiling.lenDesH * tiling.lenDesW
    blockNum = pl.get_block_num()
    coreId = pl.get_block_idx()

    g2 = _sp_group([SP_G8, SP_LANES], pl.DT_FP32, SP_ADDR_2D, SP_2D_MUTEX_Z)
    g2d = g2[0]
    p_acc = g2[1]
    tmp2d = g2[2]
    l2d = g2[3]
    zeros2d = g2[4]
    maskA = _sp_tile([SP_G8, SP_LANES], pl.DT_UINT8, SP_ADDR_MASK, [1])
    maskB = _sp_tile([SP_G8, SP_LANES], pl.DT_UINT8, SP_ADDR_MASK_Z2, [2])
    y_c = pl.make_tile_group(
        type=pl.TileType(
            shape=[SP_G8, 1],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            layout=pl.DN,
        ),
        addrs=SP_ADDR_YC,
        mutex_ids=[3],
    ).current()
    out_tile = _sp_tile([1, SP_G8], y_dtype, SP_ADDR_OUT, [6])  # noqa: F821

    with pl.section_vector():
        # lane index over the 1024-lane window (exact fp32 integers)
        for i in pl.range(0, SP_G8 * SP_LANES, 1):
            pl.setval(l2d, i, i)
        pl.expands(zeros2d, 0.0)
        chunks = (rowsTotal + SP_G8 - 1) // SP_G8
        cIdx = coreId
        while cIdx < chunks:
            rowBase = cIdx * SP_G8
            i = 0
            while i < SP_G8:
                row = rowBase + i
                if row < rowsTotal:
                    h, gRowBase = _sep_row_decomp(tiling, row)
                    val = 0.0
                    if _sp_h_active(tiling, h) == 1:
                        inYStart, hEnd, capH = _h_tent_pre(tiling, h)
                        invDenH = 1.0 / tiling.denH
                        extra = 0.0
                        pl.expands(p_acc, 0.0)
                        inY = inYStart
                        while inY < tiling.lenDesH:
                            numH = tiling.numBaseH + inY * tiling.numStepH
                            if numH <= hEnd:
                                cnumH = pl.min(pl.max(numH, 0), capH)
                                distH = pl.max(
                                    cnumH - h * tiling.denH, h * tiling.denH - cnumH
                                )
                                if distH < tiling.denH:
                                    aW = (tiling.denH - distH) * invDenH * invScale
                                    off = gRowBase + inY * wExt
                                    astart = (off // SP_LANES) * SP_LANES
                                    if astart + SP_G8 * SP_LANES > gradsTotal:
                                        # Keep the full 8-row load inside the tensor; sum remaining lanes scalar-wise.
                                        astart = (
                                            (gradsTotal - SP_G8 * SP_LANES) // SP_LANES
                                        ) * SP_LANES
                                    skew = off - astart
                                    laneHi = skew + wExt
                                    tileHi = pl.min(laneHi, SP_G8 * SP_LANES)
                                    pl.load(g2d, grads2d, [astart // SP_LANES, 0])
                                    # lane l is valid iff skew <= l < laneHi
                                    pl.lt(maskA, l2d, 1.0 * skew)
                                    pl.select(g2d, maskA, zeros2d, g2d, tmp2d)
                                    pl.lt(maskB, l2d, 1.0 * tileHi)
                                    pl.select(g2d, maskB, g2d, zeros2d, tmp2d)
                                    pl.axpy(p_acc, g2d, aW)
                                    q = pl.max(SP_G8 * SP_LANES, skew)
                                    while q < laneHi:
                                        extra = extra + grads1d[0, astart + q] * aW
                                        q += 1
                                inY += 1
                            else:
                                inY = tiling.lenDesH
                        pl.sum(y_c, p_acc, tmp2d, dim=0)
                        # Deterministic V->S ordering before the scalar reads
                        # (same explicit contract as the separable path).
                        pl.system.sync_src(
                            set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5
                        )
                        pl.system.sync_dst(
                            set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5
                        )
                        val = (
                            pl.getval(y_c, 0)
                            + pl.getval(y_c, 1)
                            + pl.getval(y_c, 2)
                            + pl.getval(y_c, 3)
                            + pl.getval(y_c, 4)
                            + pl.getval(y_c, 5)
                            + pl.getval(y_c, 6)
                            + pl.getval(y_c, 7)
                        ) * scale + extra * scale
                    pl.setval(out_tile, i, val)
                i += 1
            if rowBase + SP_G8 <= rowsTotal:
                pl.store(y_tensor, out_tile, [0, rowBase])
            else:
                q = 0
                while rowBase + q < rowsTotal:
                    y_tensor[0, rowBase + q] = pl.getval(out_tile, q)
                    q += 1
            cIdx += blockNum


def _sp_t_value(
    grads1d,
    grads2d,
    tiling,
    g2d,
    p_acc,
    w2d,
    tmp2d,
    l2d,
    zeros2d,
    maskA,
    maskB,
    y_c,
    row,
    gradsTotal,
):
    """One Form-T output row: weighted contiguous H reduce (spPath == 5)."""
    lenDesH = tiling.lenDesH
    stepH = pl.max(tiling.numStepH, 1)
    invDenH = 1.0 / tiling.denH
    invScale = tiling.overflowInvScale
    scale = tiling.overflowScale
    h, gRowBase = _sep_row_decomp(tiling, row)
    val = 0.0
    if _sp_h_active(tiling, h) == 1:
        inYStart, hEnd, capH = _h_tent_pre(tiling, h)
        inYEnd = pl.min((hEnd - tiling.numBaseH) // stepH + 1, lenDesH)
        count = inYEnd - inYStart
        base = gRowBase + inYStart
        astart = (base // SP_LANES) * SP_LANES
        if astart + SP_G8 * SP_LANES > gradsTotal:
            # keep the 8-row window inside the tensor; lanes past the window
            # are summed scalar-wise below.
            astart = ((gradsTotal - SP_G8 * SP_LANES) // SP_LANES) * SP_LANES
        skew = base - astart
        laneHi = skew + count
        pl.load(g2d, grads2d, [astart // SP_LANES, 0])
        # lane l is in range iff skew <= l < skew+count
        pl.lt(maskA, l2d, 1.0 * skew)
        pl.select(g2d, maskA, zeros2d, g2d, tmp2d)
        pl.lt(maskB, l2d, 1.0 * laneHi)
        pl.select(g2d, maskB, g2d, zeros2d, tmp2d)
        # numH(l) = numBaseH + (inYStart + l - skew)*numStepH
        pl.adds(w2d, l2d, -1.0 * skew)
        pl.muls(w2d, w2d, 1.0 * tiling.numStepH)
        pl.adds(w2d, w2d, 1.0 * (tiling.numBaseH + inYStart * tiling.numStepH))
        # cnum = min(max(numH, 0), capH)
        pl.relu(w2d, w2d)
        pl.muls(tmp2d, w2d, -1.0)
        pl.adds(tmp2d, tmp2d, 1.0 * capH)
        pl.relu(tmp2d, tmp2d)
        pl.muls(tmp2d, tmp2d, -1.0)
        pl.adds(tmp2d, tmp2d, 1.0 * capH)
        # tent: relu(denH - |cnum - h*denH|)/denH * invScale
        pl.adds(tmp2d, tmp2d, -1.0 * (h * tiling.denH))
        pl.abs(w2d, tmp2d)
        pl.muls(w2d, w2d, -1.0)
        pl.adds(w2d, w2d, 1.0 * tiling.denH)
        pl.relu(w2d, w2d)
        pl.muls(w2d, w2d, invDenH * invScale)
        # masked product (zero-weight lanes stay exact 0)
        pl.mul(p_acc, g2d, w2d)
        pl.ne(maskA, w2d, 0.0)
        pl.select(p_acc, maskA, p_acc, zeros2d, tmp2d)
        pl.sum(y_c, p_acc, tmp2d, dim=0)
        pl.system.sync_src(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5)
        pl.system.sync_dst(set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5)
        val = (
            pl.getval(y_c, 0)
            + pl.getval(y_c, 1)
            + pl.getval(y_c, 2)
            + pl.getval(y_c, 3)
            + pl.getval(y_c, 4)
            + pl.getval(y_c, 5)
            + pl.getval(y_c, 6)
            + pl.getval(y_c, 7)
        ) * scale
        # lanes past the 8-row window: same H tent, scalar-wise
        q = pl.max(SP_G8 * SP_LANES, skew)
        while q < laneHi:
            numHq = tiling.numBaseH + (inYStart + q - skew) * tiling.numStepH
            cnumHq = pl.min(pl.max(numHq, 0), capH)
            distHq = pl.max(cnumHq - h * tiling.denH, h * tiling.denH - cnumHq)
            if distHq < tiling.denH:
                val = (
                    val
                    + grads1d[0, astart + q]
                    * ((tiling.denH - distHq) * invDenH * invScale)
                    * scale
                )
            q += 1
    return val


def _sparse_h_path_t(grads, y, tiling):
    """Form-T: single grads column; reduce each contiguous H run.
    One core owns each 8-row or 32-element output block, including zero columns."""
    grads2d = pl.make_tensor(
        grads,
        [FICTIONAL_EXTENT, SP_LANES],
        [SP_LANES, 1],
        dtype=grads_dtype,  # noqa: F821 (datatype injected by the JIT)
    )
    grads1d = pl.make_tensor(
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

    rowElems = tiling.rowElems
    rowsTotal = tiling.rowsTotal
    yTotal = rowsTotal * rowElems
    gradsTotal = tiling.lenN * tiling.lenC * tiling.lenDesH * tiling.lenDesW
    blockNum = pl.get_block_num()
    coreId = pl.get_block_idx()

    g2 = _sp_group([SP_G8, SP_LANES], pl.DT_FP32, SP_ADDR_2D, SP_2D_MUTEX_T)
    g2d = g2[0]
    p_acc = g2[1]
    w2d = g2[2]
    tmp2d = g2[3]
    l2d = g2[4]
    zeros2d = g2[5]
    maskA = _sp_tile([SP_G8, SP_LANES], pl.DT_UINT8, SP_ADDR_MASK, [1])
    maskB = _sp_tile([SP_G8, SP_LANES], pl.DT_UINT8, SP_ADDR_MASK_Z2, [2])
    y_c = pl.make_tile_group(
        type=pl.TileType(
            shape=[SP_G8, 1],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            layout=pl.DN,
        ),
        addrs=SP_ADDR_YC,
        mutex_ids=[3],
    ).current()
    out_tile = _sp_tile([1, 32], y_dtype, SP_ADDR_OUT, [6])  # noqa: F821
    out8 = _sp_tile([1, SP_G8], y_dtype, SP_ADDR_OUT8, [7])  # noqa: F821

    with pl.section_vector():
        for i in pl.range(0, SP_G8 * SP_LANES, 1):
            pl.setval(l2d, i, i)
        pl.expands(zeros2d, 0.0)
        if rowElems == 1:
            # single-column rows: 8-row (32 B) chunks, one owner each
            chunks = (rowsTotal + SP_G8 - 1) // SP_G8
            cIdx = coreId
            while cIdx < chunks:
                rowBase = cIdx * SP_G8
                i = 0
                while i < SP_G8:
                    if rowBase + i < rowsTotal:
                        pl.setval(
                            out8,
                            i,
                            _sp_t_value(
                                grads1d,
                                grads2d,
                                tiling,
                                g2d,
                                p_acc,
                                w2d,
                                tmp2d,
                                l2d,
                                zeros2d,
                                maskA,
                                maskB,
                                y_c,
                                rowBase + i,
                                gradsTotal,
                            ),
                        )
                    i += 1
                if rowBase + SP_G8 <= rowsTotal:
                    pl.store(y_tensor, out8, [0, rowBase])
                else:
                    q = rowBase
                    while q < rowsTotal:
                        y_tensor[0, q] = pl.getval(out8, q - rowBase)
                        q += 1
                cIdx += blockNum
        else:
            totalBlocks = (yTotal + 31) // 32
            blk = coreId
            while blk < totalBlocks:
                L = blk * 32
                pl.expands(out_tile, 0.0)
                r = (L + rowElems - 1) // rowElems
                rHi = pl.min(rowsTotal, (L + 31) // rowElems + 1)
                while r < rHi:
                    lin = r * rowElems
                    if lin >= L and lin < L + 32 and lin < yTotal:
                        pl.setval(
                            out_tile,
                            lin - L,
                            _sp_t_value(
                                grads1d,
                                grads2d,
                                tiling,
                                g2d,
                                p_acc,
                                w2d,
                                tmp2d,
                                l2d,
                                zeros2d,
                                maskA,
                                maskB,
                                y_c,
                                r,
                                gradsTotal,
                            ),
                        )
                    r += 1
                if L + 32 <= yTotal:
                    pl.store(y_tensor, out_tile, [0, L])
                else:
                    q = L
                    while q < yTotal:
                        y_tensor[0, q] = pl.getval(out_tile, q - L)
                        q += 1
                blk += blockNum
