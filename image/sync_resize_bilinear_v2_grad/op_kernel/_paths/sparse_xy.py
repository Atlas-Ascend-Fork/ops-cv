# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""稀疏 H 的 lane 窄带形态：Form-X（NCHW / NHWC C==1，[G,128] w-group tent）
与 Form-Y（NHWC W0==1，W 收缩退化为列和）。"""

import pypto_pro.language as pl

from .common import (
    FICTIONAL_EXTENT,
    SP_2D_MUTEX_X,
    SP_2D_MUTEX_Y,
    SP_ADDR_2D,
    SP_ADDR_IOTAG,
    SP_ADDR_MASK,
    SP_ADDR_MASK1,
    SP_ADDR_OUT,
    SP_ADDR_SMALL,
    SP_ADDR_WVEC,
    SP_ADDR_YC,
    SP_ADDR_YACCY,
    SP_ADDR_YCY,
    SP_G32,
    SP_G8,
    SP_LANES,
    SP_SMALL_MUTEX_IDS,
    _h_tent_pre,
    _sp_group,
    _sp_h_active,
    _sp_tile,
)


def _sp_range(tiling):
    """Return coreId, blockNum and this core's contiguous block/element ranges.
    Whole output blocks have one owner, including boundary rows."""
    blockNum = pl.get_block_num()
    coreId = pl.get_block_idx()
    yTotal = tiling.lenN * tiling.lenC * tiling.lenSrcH * tiling.lenSrcW
    totalBlocks = (yTotal + 31) // 32
    perCore = (totalBlocks + blockNum - 1) // blockNum
    bLo = coreId * perCore
    bHi = pl.min(bLo + perCore, totalBlocks)
    return coreId, blockNum, bLo, bHi, bLo * 32, pl.min(bHi * 32, yTotal)


def _sp_emit(y_tensor, out_tile, lin, val, curBlk, dirty):
    """Stage one output element and flush completed blocks; return (curBlk, dirty)."""
    blkOf = lin // 32
    if blkOf != curBlk:
        if dirty == 1:
            pl.store(y_tensor, out_tile, [0, curBlk * 32])
        curBlk = blkOf
        pl.expands(out_tile, 0.0)
        dirty = 0
    pl.setval(out_tile, lin - blkOf * 32, val)
    return curBlk, 1


def _sp_zero_row(y_tensor, out_tile, linRow, lo, hi, curBlk, dirty):
    """Emit structural zeros for the inactive row segment [lo, hi)."""
    i = lo
    while i < hi:
        curBlk, dirty = _sp_emit(y_tensor, out_tile, linRow + i, 0.0, curBlk, dirty)
        i += 1
    return curBlk, dirty


def _sp_flush_block(y_tensor, out_tile, curBlk, yTotal):
    """Flush the last staged block; scalar stores avoid overrunning a partial tail."""
    blkLin = curBlk * 32
    if blkLin + 32 <= yTotal:
        pl.store(y_tensor, out_tile, [0, blkLin])
    else:
        q = blkLin
        while q < yTotal:
            y_tensor[0, q] = pl.getval(out_tile, q - blkLin)
            q += 1


def _sp_phase_a(y_tensor, tiling, out_tile, coreId, blockNum):
    """Striped zero fill of all y blocks that hold no [hLo, hHi] interval data."""
    yTotal = tiling.lenN * tiling.lenC * tiling.lenSrcH * tiling.lenSrcW
    totalBlocks = (yTotal + 31) // 32
    planeSpan = tiling.lenSrcH * tiling.rowElems
    pl.expands(out_tile, 0.0)
    blk = coreId
    while blk < totalBlocks:
        L = blk * 32
        Lhi = pl.min(L + 32, yTotal)
        p0 = L // planeSpan
        p1 = (Lhi - 1) // planeSpan
        actv = 0
        p = p0
        while p <= p1:
            aLo = p * planeSpan + tiling.hLo * tiling.rowElems
            aHi = p * planeSpan + (tiling.hHi + 1) * tiling.rowElems
            if L < aHi and aLo < Lhi:
                actv = 1
            p += 1
        if actv == 0:
            if L + 32 <= yTotal:
                pl.store(y_tensor, out_tile, [0, L])
            else:
                q = L
                while q < yTotal:
                    y_tensor[0, q] = pl.getval(out_tile, q - L)
                    q += 1
        blk += blockNum


def _sp_x_block(
    grads_tensor,
    tiling,
    g_win,
    t_vec,
    iota,
    v_vec,
    t2d,
    cnum2d,
    tent2d,
    p2d,
    p_acc,
    zeros2d,
    mask2d,
    mask1,
    wMat2d,
    gRowBase,
    h,
    b,
):
    """Form-X: H-contract one input block, apply masked W tents and accumulate row-major.
    Reduce once after all blocks: TADD cannot accumulate the [G,1] reduction output."""
    inYStart, hEnd, capH = _h_tent_pre(tiling, h)
    invDenH = 1.0 / tiling.denH
    invScale = tiling.overflowInvScale
    validN = pl.min(SP_LANES, tiling.wExt - b * SP_LANES)

    pl.expands(t_vec, 0.0)
    inY = inYStart
    while inY < tiling.lenDesH:
        numH = tiling.numBaseH + inY * tiling.numStepH
        if numH <= hEnd:
            cnumH = pl.min(pl.max(numH, 0), capH)
            distH = pl.max(cnumH - h * tiling.denH, h * tiling.denH - cnumH)
            if distH < tiling.denH:
                aW = (tiling.denH - distH) * invDenH * invScale
                off = gRowBase + inY * tiling.wExt + b * SP_LANES
                if validN < SP_LANES:
                    pl.expands(g_win, 0.0)
                pl.set_validshape(g_win, [1, validN])
                pl.load(g_win, grads_tensor, [0, off])
                pl.axpy(t_vec, g_win, aW)
            inY += 1
        else:
            inY = tiling.lenDesH
    if validN < SP_LANES:
        # tail block: MTE2 rounds the load to 32B, leaving GM garbage in lanes
        # [validN, validN+8) — zero them before the broadcast (those lanes sit
        # at clamp-to-boundary tent weight 1 and would corrupt the last column)
        pl.lt(mask1, iota, 1.0 * validN)
        pl.select(t_vec, mask1, t_vec, 0.0, g_win)

    # T broadcast over the w-group rows: t2d[j, l] = t_vec[l]
    pl.expand_add(t2d, zeros2d, t_vec, dim=1)
    # clamped numW lanes: v_vec[l] (exact integers < 2^24, host-gated)
    pl.muls(v_vec, iota, tiling.numStepW)
    pl.adds(v_vec, v_vec, tiling.numBaseW + b * SP_LANES * tiling.numStepW)
    pl.relu(v_vec, v_vec)
    pl.neg(v_vec, v_vec)
    pl.adds(v_vec, v_vec, (tiling.lenSrcW - 1) * tiling.denW)
    pl.relu(v_vec, v_vec)
    pl.neg(v_vec, v_vec)
    pl.adds(v_vec, v_vec, (tiling.lenSrcW - 1) * tiling.denW)
    pl.expand_add(cnum2d, zeros2d, v_vec, dim=1)
    # tent over (w-group j, lane l): relu(denW - |cnum[l] - w_j*denW|) * invDenW
    pl.sub(tent2d, cnum2d, wMat2d)
    pl.abs(tent2d, tent2d)
    pl.neg(tent2d, tent2d)
    pl.adds(tent2d, tent2d, tiling.denW)
    pl.relu(tent2d, tent2d)
    pl.muls(tent2d, tent2d, 1.0 / tiling.denW)
    # masked product (zero-weight lanes exact 0 even for NaN/Inf T)
    pl.ne(mask2d, tent2d, 0.0)
    pl.mul(p2d, t2d, tent2d)
    pl.select(p2d, mask2d, p2d, 0.0, cnum2d)
    pl.add(p_acc, p_acc, p2d)


def _sparse_h_path_x(grads, y, tiling):
    """Form-X sparse-H entry: unit grads inner stride (NCHW / NHWC C==1)."""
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
    if tiling.lenSrcW <= SP_G8:
        _sp_x_body(grads_tensor, y_tensor, tiling, SP_G8)
    else:
        _sp_x_body(grads_tensor, y_tensor, tiling, SP_G32)


def _sp_x_body(grads_tensor, y_tensor, tiling, G):
    """Form-X compute (G = compile-time w-group width 8 or 32)."""
    lenSrcH = tiling.lenSrcH
    lenSrcW = tiling.lenSrcW
    rowElems = tiling.rowElems
    nGroups = (lenSrcW + G - 1) // G
    wBlocks = (tiling.lenDesW + SP_LANES - 1) // SP_LANES
    scale = tiling.overflowScale

    coreId, blockNum, bLo, bHi, linLo, linHi = _sp_range(tiling)

    g2 = _sp_group([G, SP_LANES], pl.DT_FP32, SP_ADDR_2D, SP_2D_MUTEX_X)
    t2d = g2[0]
    cnum2d = g2[1]
    tent2d = g2[2]
    p2d = g2[3]
    p_acc = g2[4]
    zeros2d = g2[5]
    wBase2d = g2[6]
    wMat2d = g2[7]
    mask2d = _sp_tile([G, SP_LANES], pl.DT_UINT8, SP_ADDR_MASK, [1])
    mask1 = _sp_tile([1, SP_LANES], pl.DT_UINT8, SP_ADDR_MASK1, [1])
    small = _sp_group([1, SP_LANES], pl.DT_FP32, SP_ADDR_SMALL, SP_SMALL_MUTEX_IDS)
    g_win = small[0]
    t_vec = small[1]
    iota = small[2]
    v_vec = small[3]
    t_1 = pl.TileType(
        shape=[G, 1], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec, layout=pl.DN
    )
    wBase = pl.make_tile_group(type=t_1, addrs=SP_ADDR_WVEC, mutex_ids=[3]).current()
    y_c = pl.make_tile_group(type=t_1, addrs=SP_ADDR_YC, mutex_ids=[3]).current()
    out_tile = _sp_tile([1, 32], y_dtype, SP_ADDR_OUT, [6])  # noqa: F821

    with pl.section_vector():
        # lane iota [0..127] (same form as the separable path's _sep_init_lanes)
        for i in pl.range(0, SP_LANES, 1):
            pl.setval(iota, i, i)
        pl.expands(zeros2d, 0.0)
        # static w-group lane centres: wBase[j] = j*denW (exact integers; every
        # j < G is written, so no lane of wMat2d is ever left undefined — an
        # undefined centre would make tent2d NaN and poison the lane reduce).
        for j in pl.range(0, G, 1):
            pl.setval(wBase, j, 1.0 * (j * tiling.denW))
        pl.expand_add(wBase2d, zeros2d, wBase, dim=0)

        _sp_phase_a(y_tensor, tiling, out_tile, coreId, blockNum)

        if bLo < bHi:
            rLo = linLo // rowElems
            rHi = (linHi - 1) // rowElems
            pLo = rLo // lenSrcH
            pHi = rHi // lenSrcH
            curBlk = bLo - 1
            dirty = 0
            p = pLo
            while p <= pHi:
                h = pl.max(tiling.hLo, rLo - p * lenSrcH)
                hEndRow = pl.min(tiling.hHi, rHi - p * lenSrcH)
                while h <= hEndRow:
                    r = p * lenSrcH + h
                    linRow = r * rowElems
                    wLo = pl.max(0, linLo - linRow)
                    wHi = pl.min(rowElems, linHi - linRow)
                    if tiling.isNHWC == 1:
                        gRowBase = p * tiling.lenDesH * tiling.wExt
                    else:
                        gRowBase = p * tiling.lenDesH * tiling.lenDesW
                    if _sp_h_active(tiling, h) == 1:
                        g = 0
                        while g < nGroups:
                            gwLo = pl.max(wLo, g * G)
                            gwHi = pl.min(wHi, (g + 1) * G)
                            if gwLo < gwHi:
                                pl.expands(p_acc, 0.0)
                                pl.adds(
                                    wMat2d,
                                    wBase2d,
                                    1.0 * ((g * G) * tiling.denW),
                                )
                                b = 0
                                while b < wBlocks:
                                    _sp_x_block(
                                        grads_tensor,
                                        tiling,
                                        g_win,
                                        t_vec,
                                        iota,
                                        v_vec,
                                        t2d,
                                        cnum2d,
                                        tent2d,
                                        p2d,
                                        p_acc,
                                        zeros2d,
                                        mask2d,
                                        mask1,
                                        wMat2d,
                                        gRowBase,
                                        h,
                                        b,
                                    )
                                    b += 1
                                # single group reduce: y_c[j] = sum_l p_acc[j, l]
                                pl.sum(y_c, p_acc, cnum2d, dim=0)
                                w = gwLo
                                while w < gwHi:
                                    val = pl.getval(y_c, w - g * G) * scale
                                    curBlk, dirty = _sp_emit(
                                        y_tensor,
                                        out_tile,
                                        linRow + w,
                                        val,
                                        curBlk,
                                        dirty,
                                    )
                                    w += 1
                            g += 1
                    else:
                        curBlk, dirty = _sp_zero_row(
                            y_tensor, out_tile, linRow, wLo, wHi, curBlk, dirty
                        )
                    h += 1
                p += 1
            if dirty == 1:
                _sp_flush_block(
                    y_tensor,
                    out_tile,
                    curBlk,
                    tiling.lenN * tiling.lenC * tiling.lenSrcH * tiling.lenSrcW,
                )


def _sparse_h_path_y(grads, y, tiling):
    """Form-Y sparse-H entry: NHWC with W0 == 1 (W-contraction = column sum)."""
    y_tensor = pl.make_tensor(
        y,
        [1, FICTIONAL_EXTENT],
        [FICTIONAL_EXTENT, 1],
        dtype=y_dtype,  # noqa: F821 (datatype injected by the JIT)
    )
    lenC = tiling.lenC
    # 2D view of grads as [rows, C] (row stride C): each [128, C] block is one
    # contiguous 128*C-element run of the (inX, c)-flattened grads row.
    grads2d = pl.make_tensor(
        grads,
        [FICTIONAL_EXTENT, lenC],
        [lenC, 1],
        dtype=grads_dtype,  # noqa: F821 (datatype injected by the JIT)
    )

    lenSrcH = tiling.lenSrcH
    rowElems = tiling.rowElems
    wBlocks = (tiling.lenDesW + SP_LANES - 1) // SP_LANES
    scale = tiling.overflowScale

    coreId, blockNum, bLo, bHi, linLo, linHi = _sp_range(tiling)

    g2 = _sp_group([SP_LANES, 32], pl.DT_FP32, SP_ADDR_2D, SP_2D_MUTEX_Y)
    g2d = g2[0]
    T2d = g2[1]
    tmp2d = g2[2]
    zeros2dY = g2[3]
    rowIdx2d = g2[4]
    t_132 = pl.TileType(
        shape=[1, 32], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )
    y_acc = pl.make_tile_group(type=t_132, addrs=SP_ADDR_YACCY, mutex_ids=[5]).current()
    y_c = pl.make_tile_group(type=t_132, addrs=SP_ADDR_YCY, mutex_ids=[5]).current()
    iotaY = pl.make_tile_group(
        type=pl.TileType(
            shape=[SP_LANES, 1],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            layout=pl.DN,
        ),
        addrs=SP_ADDR_IOTAG,
        mutex_ids=[3],
    ).current()
    maskY = _sp_tile([SP_LANES, 32], pl.DT_UINT8, SP_ADDR_MASK, [1])
    out_tile = _sp_tile([1, 32], y_dtype, SP_ADDR_OUT, [6])  # noqa: F821

    with pl.section_vector():
        pl.expands(zeros2dY, 0.0)
        for r in pl.range(0, SP_LANES, 1):
            pl.setval(iotaY, r, r)
        pl.expand_add(rowIdx2d, zeros2dY, iotaY, dim=0)
        _sp_phase_a(y_tensor, tiling, out_tile, coreId, blockNum)

        if bLo < bHi:
            rLo = linLo // rowElems
            rHi = (linHi - 1) // rowElems
            pLo = rLo // lenSrcH
            pHi = rHi // lenSrcH
            curBlk = bLo - 1
            dirty = 0
            p = pLo
            while p <= pHi:
                h = pl.max(tiling.hLo, rLo - p * lenSrcH)
                hEndRow = pl.min(tiling.hHi, rHi - p * lenSrcH)
                while h <= hEndRow:
                    r = p * lenSrcH + h
                    linRow = r * rowElems
                    cLo = pl.max(0, linLo - linRow)
                    cHi = pl.min(rowElems, linHi - linRow)
                    gRowBase = p * tiling.lenDesH * tiling.wExt
                    if _sp_h_active(tiling, h) == 1:
                        inYStart, hEnd, capH = _h_tent_pre(tiling, h)
                        invDenH = 1.0 / tiling.denH
                        invScale = tiling.overflowInvScale
                        pl.expands(y_acc, 0.0)
                        b = 0
                        while b < wBlocks:
                            validN = pl.min(SP_LANES, tiling.lenDesW - b * SP_LANES)
                            pl.expands(T2d, 0.0)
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
                                        rowIdx = (
                                            gRowBase + inY * tiling.wExt
                                        ) // lenC + b * SP_LANES
                                        pl.expands(g2d, 0.0)
                                        pl.set_validshape(g2d, [validN, lenC])
                                        pl.load(g2d, grads2d, [rowIdx, 0])
                                        pl.axpy(T2d, g2d, aW)
                                    inY += 1
                                else:
                                    inY = tiling.lenDesH
                            if validN < SP_LANES:
                                # tail block: MTE2 rounds the load to 32B, so rows
                                # [validN, validN+8/C) carry GM garbage — zero them
                                pl.lt(maskY, rowIdx2d, 1.0 * validN)
                                pl.select(T2d, maskY, T2d, 0.0, g2d)
                            pl.sum(y_c, T2d, tmp2d, dim=1)
                            pl.add(y_acc, y_acc, y_c)
                            b += 1
                        pl.muls(y_acc, y_acc, scale)
                        c = cLo
                        while c < cHi:
                            curBlk, dirty = _sp_emit(
                                y_tensor,
                                out_tile,
                                linRow + c,
                                pl.getval(y_acc, c),
                                curBlk,
                                dirty,
                            )
                            c += 1
                    else:
                        curBlk, dirty = _sp_zero_row(
                            y_tensor, out_tile, linRow, cLo, cHi, curBlk, dirty
                        )
                    h += 1
                p += 1
            if dirty == 1:
                _sp_flush_block(
                    y_tensor,
                    out_tile,
                    curBlk,
                    tiling.lenN * tiling.lenC * tiling.lenSrcH * tiling.lenSrcW,
                )
