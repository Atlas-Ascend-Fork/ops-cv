# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""可分离 tent 矩阵分支：group 路径、多核 mc 路径，以及复用其 H/W 收缩的 Form-G。"""

import pypto_pro.language as pl

from .common import (
    FICTIONAL_EXTENT,
    SEP_ADDR_MASK,
    SEP_ADDR_OUT,
    SEP_ADDR_SMALL,
    SEP_ADDR_T,
    SEP_CHUNK,
    SEP_LANES,
    SEP_LOAD,
    SEP_SMALL_MUTEX_IDS,
    SEP_TB,
    SEP_T_MUTEX_IDS,
    _sep_row_decomp,
    _sp_group,
    _sp_h_active,
)


def _sep_tiles():
    """Allocate the shared separable-path UB tile groups in a fixed order."""
    t_group = _sp_group([1, SEP_TB], grads_dtype, SEP_ADDR_T, SEP_T_MUTEX_IDS)  # noqa: F821
    out_group = pl.make_tile_group(
        type=pl.TileType(
            shape=[1, 32],
            dtype=y_dtype,  # noqa: F821 (datatype injected by the JIT)
            target_memory=pl.MemorySpace.Vec,
        ),
        addrs=SEP_ADDR_OUT,
        mutex_ids=[1],
        depth=1,
    )
    small_group = _sp_group(
        [1, SEP_LANES], pl.DT_FP32, SEP_ADDR_SMALL, SEP_SMALL_MUTEX_IDS
    )
    # The predicate group keeps its mutex: the ne -> select ordering on the
    # non-finite masking path needs the auto_mutex bookkeeping.
    mask_group = pl.make_tile_group(
        type=pl.TileType(
            shape=[1, SEP_LANES], dtype=pl.DT_UINT8, target_memory=pl.MemorySpace.Vec
        ),
        addrs=SEP_ADDR_MASK,
        mutex_ids=[3],
        depth=1,
    )
    # small_group slots: 0 ySlice | 1 bCol | 2 iota | 3 iotaDen | 4 yAcc
    #                    5 tmpP  | 6 tmpSel
    return (
        t_group,
        out_group.current(),
        small_group[0],
        small_group[1],
        small_group[2],
        small_group[3],
        small_group[4],
        small_group[5],
        small_group[6],
        mask_group.current(),
    )


def _sep_init_lanes(iota_t, iota_den, tiling):
    """Initialize lanes [0, 127] and denW-scaled exact integer coordinates."""
    for i in pl.range(0, SEP_LANES, 1):
        pl.setval(iota_t, i, i)
    pl.muls(iota_den, iota_t, tiling.denW)


def _sep_zero_all(y_tensor, out_tile, tiling):
    """Zero y in blocks owned by one core; the caller synchronizes before sparse updates."""
    yTotal = tiling.rowsTotal * tiling.rowElems
    totalBlocks = (yTotal + 31) // 32
    blockNum = pl.get_block_num()
    coreId = pl.get_block_idx()
    pl.expands(out_tile, 0.0)
    blk = coreId
    while blk < totalBlocks:
        L = blk * 32
        if L + 32 <= yTotal:
            pl.store(y_tensor, out_tile, [0, L])
        else:
            q = L
            while q < yTotal:
                y_tensor[0, q] = 0.0
                q += 1
        blk += blockNum


def _sep_emit_sparse(y_tensor, out_tile, y_acc, rowLin, rowElems, yTotal):
    """Update an active row with block load-modify-store, preserving adjacent zero rows.
    Drain the final partial block with scalar stores from its sole owner."""
    bLo = rowLin // 32
    bHi = (rowLin + rowElems - 1) // 32
    b = bLo
    while b <= bHi:
        L = b * 32
        if L + 32 <= yTotal:
            pl.load(out_tile, y_tensor, [0, L])
        else:
            pl.expands(out_tile, 0.0)
        for si in pl.range(0, 32, 1):
            lin = L + si
            if lin >= rowLin and lin < rowLin + rowElems:
                pl.setval(out_tile, si, pl.getval(y_acc, lin - rowLin))
        if L + 32 <= yTotal:
            pl.store(y_tensor, out_tile, [0, L])
        else:
            q = L
            while q < yTotal:
                y_tensor[0, q] = pl.getval(out_tile, q - L)
                q += 1
        b += 1


def _sep_h_contract(t_group, grads_tensor, tiling, h, gRowBase, yLo, yHi):
    """Contract H over [yLo, yHi); yLo=-1 leaves the lower bound unrestricted.
    Load into scratch before axpy and skip exact-zero weights to exclude NaN/Inf."""
    numBaseH = tiling.numBaseH
    numStepH = tiling.numStepH
    denH = tiling.denH
    stepH = pl.max(numStepH, 1)
    capH = (tiling.lenSrcH - 1) * denH
    invDenH = 1.0 / denH
    wExt = tiling.wExt
    gradsTotal = tiling.lenN * tiling.lenC * tiling.lenDesH * tiling.lenDesW
    invScale = tiling.overflowInvScale
    chunks = (wExt + SEP_CHUNK - 1) // SEP_CHUNK

    k = 0
    while k < chunks:
        pl.expands(t_group[k], 0.0)
        k += 1
    diffH = (h - 1) * denH - numBaseH
    inYStart = pl.max((diffH + stepH) // stepH, 0)
    hDen = h * denH
    hEnd = hDen + denH
    inY = pl.max(inYStart, yLo)
    while inY < yHi:
        numH = numBaseH + inY * numStepH
        if numH <= hEnd:
            cnumH = pl.min(pl.max(numH, 0), capH)
            distH = pl.max(cnumH - hDen, hDen - cnumH)
            if distH < denH:
                aW = (denH - distH) * invDenH * invScale
                offY = gRowBase + inY * wExt
                gWin = t_group[chunks]
                bigWin = t_group[chunks + 1]
                k = 0
                while k < chunks:
                    tk = t_group[k]
                    off = offY + k * SEP_CHUNK
                    # Load a 32 B-aligned window, clamp at the tensor end, and extract [skew, skew+TB).
                    astart = (off // 8) * 8
                    skew = off - astart
                    pl.set_validshape(
                        bigWin, [1, pl.min(SEP_LOAD, gradsTotal - astart)]
                    )
                    pl.load(bigWin, grads_tensor, [0, astart])
                    pl.move(gWin, bigWin, [0, skew])
                    pl.axpy(tk, gWin, aW)
                    k += 1
            inY += 1
        else:
            inY = yHi


def _sep_w_contract(
    t_group,
    out_tile,
    y_slice,
    b_col,
    iota_den,
    y_acc,
    tmp_p,
    tmp_sel,
    mask_pred,
    out_tensor,
    outBase,
    emitBase,
    lo,
    hi,
    tiling,
    sparse=0,
):
    """Contract W over [lo, hi) and emit at outBase + floor(emitIdx / 32) * 32.
    Group boundaries and padded workspace segments give each block one writer."""
    isNHWC = tiling.isNHWC
    lenC = tiling.lenC
    lenSrcW = tiling.lenSrcW
    lenDesW = tiling.lenDesW
    numBaseW = tiling.numBaseW
    numStepW = tiling.numStepW
    denW = tiling.denW
    stepW = pl.max(numStepW, 1)
    capW = (lenSrcW - 1) * denW
    invDenW = 1.0 / denW
    scale = tiling.overflowScale
    # Sparse single-channel rows can use the contiguous NCHW-style window.
    asNchw = (isNHWC == 0) or (sparse == 1 and lenC == 1)

    if asNchw == 0:
        # NHWC channel runs fit one move because SEP_TB includes 128 overlap lanes.
        w = lo
        while w < hi:
            pl.expands(y_slice, 0.0)
            wDen = w * denW
            lastCol = pl.min(pl.max(w - (lenSrcW - 2), 0), 1)
            wEnd = wDen + denW
            diffW = (w - 1) * denW - numBaseW
            # Column 0 also receives clamped-below samples; scan from the first grads column.
            inX = pl.max((diffW + stepW) // stepW, 0) * pl.min(w, 1)
            while inX < lenDesW:
                numW = numBaseW + inX * numStepW
                if lastCol == 1 or numW <= wEnd:
                    cnumW = pl.min(pl.max(numW, 0), capW)
                    distW = pl.max(cnumW - wDen, wDen - cnumW)
                    if distW < denW:
                        bW = (denW - distW) * invDenW
                        pos = inX * lenC
                        homeK = pos // SEP_CHUNK
                        pl.move(tmp_p, t_group[homeK], [0, pos - homeK * SEP_CHUNK])
                        pl.axpy(y_slice, tmp_p, bW)
                    inX += 1
                else:
                    inX = lenDesW
            # Un-scale before the y-dtype narrowing store.
            pl.muls(y_slice, y_slice, scale)
            # Deterministic V->S ordering (see the H-contraction note):
            # y_slice axpys -> scalar reads below.
            pl.system.sync_src(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5
            )
            pl.system.sync_dst(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5
            )
            # Keep pl.range and emit lanes in linear order; a while loop can change store ordering.
            for si in pl.range(0, SEP_LANES, 1):
                if si < lenC:
                    o = emitBase + w * lenC + si
                    cLane = o - (o // 32) * 32
                    pl.setval(out_tile, cLane, pl.getval(y_slice, si))
                    if cLane == 31:
                        pl.store(out_tensor, out_tile, [0, outBase + (o // 32) * 32])
            w += 1
    else:
        # Each 128-lane window keeps |clamp(numW)-j*denW| <= 129*denW in the exact integer domain.
        j = lo
        while j < hi:
            pl.expands(y_acc, 0.0)
            baseJ = j * denW
            hiCut = (j + SEP_LANES) * denW
            lastChunk = pl.min(pl.max(SEP_LANES - (lenSrcW - j), 0), 1)
            diffW = (j - 1) * denW - numBaseW
            # Boundary-column extension: the j == 0 chunk's lane 0 is w == 0,
            # which collects every clamped-below sample with full weight ->
            # scan from the first column.
            inX = pl.max((diffW + stepW) // stepW, 0) * pl.min(j, 1)
            while inX < lenDesW:
                numW = numBaseW + inX * numStepW
                if lastChunk == 1 or numW <= hiCut:
                    cnumW = pl.min(pl.max(numW, 0), capW)
                    baseF = 1.0 * (cnumW - baseJ)
                    # B_col over lanes: relu(denW - |baseF - i*denW|);
                    # -relu(denW-dist) would yield min(0, .) (negative
                    # past the tent), so negate BEFORE the relu.
                    pl.sub(b_col, iota_den, baseF)
                    pl.abs(b_col, b_col)
                    pl.neg(b_col, b_col)
                    pl.adds(b_col, b_col, denW)
                    pl.relu(b_col, b_col)
                    pl.muls(b_col, b_col, invDenW)
                    homeK = inX // SEP_CHUNK
                    t = pl.getval(t_group[homeK], inX - homeK * SEP_CHUNK)
                    if t - t == 0.0:
                        pl.axpy(y_acc, b_col, t)
                    else:
                        # Non-finite T (extreme-range data): zero-weight
                        # lanes must contribute exactly 0 (golden mask), so
                        # multiply first and select the mask afterwards.
                        pl.mul(tmp_p, b_col, t)
                        pl.ne(mask_pred, b_col, 0.0)
                        pl.select(tmp_p, mask_pred, tmp_p, 0.0, tmp_sel)
                        pl.add(y_acc, y_acc, tmp_p)
                    inX += 1
                else:
                    inX = lenDesW
            pl.muls(y_acc, y_acc, scale)
            pl.system.sync_src(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5
            )
            pl.system.sync_dst(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5
            )
            if sparse == 1:
                # Bulk-filled tensor: patch only this row's lanes so that the
                # zeros written for inactive neighbours inside a shared block
                # survive (load-modify-store per touched block).
                _sep_emit_sparse(
                    out_tensor,
                    out_tile,
                    y_acc,
                    emitBase + j,
                    hi - j,
                    tiling.rowsTotal * tiling.rowElems,
                )
            elif hi - j <= 32:
                # Keep pl.range for store ordering; narrow rows need only the staging block lanes.
                for si in pl.range(0, 32, 1):
                    if j + si < hi:
                        o = emitBase + j + si
                        cLane = o - (o // 32) * 32
                        pl.setval(out_tile, cLane, pl.getval(y_acc, si))
                        if cLane == 31:
                            pl.store(
                                out_tensor, out_tile, [0, outBase + (o // 32) * 32]
                            )
            else:
                for si in pl.range(0, SEP_LANES, 1):
                    if j + si < hi:
                        o = emitBase + j + si
                        cLane = o - (o // 32) * 32
                        pl.setval(out_tile, cLane, pl.getval(y_acc, si))
                        if cLane == 31:
                            pl.store(
                                out_tensor, out_tile, [0, outBase + (o // 32) * 32]
                            )
            j += SEP_LANES


def _separable_path(grads, y, tiling):
    """Compute y = A @ G @ B^T with exact zero-weight tests and fixed accumulation order."""
    # Typed GM views (created in the path body, not in an inlined helper).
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

    rowElems = tiling.rowElems
    rowsTotal = tiling.rowsTotal
    grpRows = tiling.groupRows
    wExt = tiling.wExt

    chunks = (wExt + SEP_CHUNK - 1) // SEP_CHUNK
    numGroups = (rowsTotal + grpRows - 1) // grpRows
    blockNum = pl.get_block_num()
    coreId = pl.get_block_idx()
    grpFactor = numGroups // blockNum
    grpTail = numGroups - grpFactor * blockNum
    grpNum = grpFactor + pl.min(pl.max(grpTail - coreId, 0), 1)
    grpStart = coreId * grpFactor + pl.min(coreId, grpTail)

    (
        t_group,
        out_tile,
        y_slice,
        b_col,
        iota_t,
        iota_den,
        y_acc,
        tmp_p,
        tmp_sel,
        mask_pred,
    ) = _sep_tiles()

    with pl.section_vector():
        _sep_init_lanes(iota_t, iota_den, tiling)

        if tiling.rowZeroFill == 1:
            # Sparse-row output: bulk zero the whole tensor (one owner per
            # 32-element block) before any row work; rows without H-tent
            # weight are then skipped instead of emitted element-wise.
            _sep_zero_all(y_tensor, out_tile, tiling)
            pl.system.bar_mte3()
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)

        gi = grpStart
        while gi < grpStart + grpNum:
            rowBase = gi * grpRows
            rowCount = pl.min(grpRows, rowsTotal - rowBase)
            r = 0
            while r < rowCount:
                row = rowBase + r
                h, gRowBase = _sep_row_decomp(tiling, row)
                rowActive = 1
                if tiling.rowZeroFill == 1:
                    rowActive = _sp_h_active(tiling, h)
                if rowActive == 0:
                    r += 1
                else:
                    _sep_h_contract(
                        t_group, grads_tensor, tiling, h, gRowBase, -1, tiling.lenDesH
                    )
                    k = 0
                    while k < chunks:
                        pl.set_validshape(t_group[k], [1, SEP_TB])
                        k += 1
                    # Order vector axpy writes before scalar getval reads explicitly.
                    pl.system.sync_src(
                        set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5
                    )
                    pl.system.sync_dst(
                        set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5
                    )

                    # W-contraction + emit: emitBase is the row's linear base
                    # (group boundaries are 32-element aligned, so every emitted
                    # chunk has exactly one owner across cores).
                    rowLin = row * rowElems
                    _sep_w_contract(
                        t_group,
                        out_tile,
                        y_slice,
                        b_col,
                        iota_den,
                        y_acc,
                        tmp_p,
                        tmp_sel,
                        mask_pred,
                        y_tensor,
                        0,
                        rowLin,
                        0,
                        tiling.lenSrcW,
                        tiling,
                        tiling.rowZeroFill,
                    )
                    r += 1

            # Only the final group owns the partial tail and drains it with scalar stores.
            myEnd = (rowBase + rowCount) * rowElems
            endAll = rowsTotal * rowElems
            if myEnd == endAll and tiling.rowZeroFill == 0:
                tail = (endAll // 32) * 32
                for q in pl.range(0, 32, 1):
                    if tail + q < endAll:
                        y_tensor[0, tail + q] = pl.getval(out_tile, q)
            gi += 1


def _separable_path_mc(grads, ws, y, tiling):
    """Compute H partials, combine segments, contract W, then copy staged output.
    Every worker reaches all three barriers; segment order is fixed by shape.
    Cross-core data uses MTE3 stores, barriers and ordered MTE2 loads."""
    # Typed GM views (created in the path body, not in an inlined helper) —
    # the multi-core path additionally types the fp32 workspace staging.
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
    ws_tensor = pl.make_tensor(
        ws, [1, FICTIONAL_EXTENT], [FICTIONAL_EXTENT, 1], dtype=pl.DT_FP32
    )

    isNHWC = tiling.isNHWC
    lenDesH = tiling.lenDesH
    lenSrcW = tiling.lenSrcW
    rowElems = tiling.rowElems
    rowsTotal = tiling.rowsTotal
    wExt = tiling.wExt
    P = tiling.mcP
    wPerSeg = tiling.mcWPerSeg
    wSegs = tiling.mcWSegs

    chunks = (wExt + SEP_CHUNK - 1) // SEP_CHUNK
    itemsA = rowsTotal * P
    slotT = chunks * SEP_TB
    wsStride = ((rowElems + 31) // 32) * 32
    wsTBase = itemsA * slotT
    wsYBase = wsTBase + rowsTotal * slotT

    blockNum = pl.get_block_num()
    coreId = pl.get_block_idx()

    (
        t_group,
        out_tile,
        y_slice,
        b_col,
        iota_t,
        iota_den,
        y_acc,
        tmp_p,
        tmp_sel,
        mask_pred,
    ) = _sep_tiles()

    with pl.section_vector():
        _sep_init_lanes(iota_t, iota_den, tiling)

        # ---------------- phase A: H partials ----------------
        item = coreId
        while item < itemsA:
            row = item // P
            seg = item - row * P
            segLo = seg * lenDesH // P
            segHi = (seg + 1) * lenDesH // P
            h, gRowBase = _sep_row_decomp(tiling, row)
            # the previous item's partial store (MTE3 read) must finish before
            # this item's vector fill overwrites the accumulator slots
            pl.system.sync_src(
                set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=2
            )
            pl.system.sync_dst(
                set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=2
            )
            _sep_h_contract(t_group, grads_tensor, tiling, h, gRowBase, segLo, segHi)
            # V-pipe axpys must complete before the MTE3 partial store
            pl.system.sync_src(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=3
            )
            pl.system.sync_dst(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=3
            )
            k = 0
            while k < chunks:
                pl.set_validshape(t_group[k], [1, SEP_TB])
                pl.store(ws_tensor, t_group[k], [0, item * slotT + k * SEP_TB])
                k += 1
            item += blockNum
        pl.system.bar_mte3()
        pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)

        # ---------------- phase B0: combine partials in segment order ----------------
        row = coreId
        while row < rowsTotal:
            pl.system.sync_src(
                set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=2
            )
            pl.system.sync_dst(
                set_pipe=pl.PipeType.MTE3, wait_pipe=pl.PipeType.V, event_id=2
            )
            k = 0
            while k < chunks:
                pl.expands(t_group[k], 0.0)
                k += 1
            gWin = t_group[chunks]
            bigWin = t_group[chunks + 1]
            p = 0
            while p < P:
                k = 0
                while k < chunks:
                    # load -> move -> axpy: the tile-group bridge (a direct
                    # load-into-accumulator is avoided)
                    pl.set_validshape(bigWin, [1, SEP_TB])
                    pl.load(bigWin, ws_tensor, [0, (row * P + p) * slotT + k * SEP_TB])
                    pl.move(gWin, bigWin, [0, 0])
                    pl.axpy(t_group[k], gWin, 1.0)
                    k += 1
                p += 1
            pl.system.sync_src(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=3
            )
            pl.system.sync_dst(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=3
            )
            k = 0
            while k < chunks:
                pl.set_validshape(t_group[k], [1, SEP_TB])
                pl.store(ws_tensor, t_group[k], [0, wsTBase + row * slotT + k * SEP_TB])
                k += 1
            row += blockNum
        pl.system.bar_mte3()
        pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)

        # ---------------- phase B1: W-contraction, emit to padded wsY ----------------
        itemsB = rowsTotal * wSegs
        item = coreId
        while item < itemsB:
            row = item // wSegs
            sIdx = item - row * wSegs

            k = 0
            while k < chunks:
                pl.set_validshape(t_group[k], [1, SEP_TB])
                pl.load(t_group[k], ws_tensor, [0, wsTBase + row * slotT + k * SEP_TB])
                k += 1
            # MTE2 loads must land before the W-contraction consumes T:
            # V-pipe moves (NHWC) and S-pipe getvals (NCHW) both read the slots
            if isNHWC == 1:
                pl.system.sync_src(
                    set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=6
                )
                pl.system.sync_dst(
                    set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=6
                )
            else:
                pl.system.sync_src(
                    set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.S, event_id=7
                )
                pl.system.sync_dst(
                    set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.S, event_id=7
                )

            rowBaseY = wsYBase + row * wsStride
            lo = sIdx * wPerSeg
            hi = pl.min(lo + wPerSeg, lenSrcW)
            _sep_w_contract(
                t_group,
                out_tile,
                y_slice,
                b_col,
                iota_den,
                y_acc,
                tmp_p,
                tmp_sel,
                mask_pred,
                ws_tensor,
                rowBaseY,
                0,
                lo,
                hi,
                tiling,
            )
            # tail drain: the last segment's item stores the row's partial
            # block as a whole [1,32] tile (scalar GM write bursts are
            # unreliable on A5; the padding lanes past rowElems are never read)
            if sIdx == wSegs - 1:
                tail = (rowElems // 32) * 32
                if tail < rowElems:
                    pl.store(ws_tensor, out_tile, [0, rowBaseY + tail])
            item += blockNum
        pl.system.bar_mte3()
        pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)

        # ---------------- phase C: copy wsY -> y ----------------
        yTotal = rowsTotal * rowElems
        totalBlocks = (yTotal + 31) // 32
        blk = coreId
        while blk < totalBlocks:
            base = blk * 32
            q = 0
            while q < 32:
                lin = base + q
                if lin < yTotal:
                    r = lin // rowElems
                    o = lin - r * rowElems
                    pl.setval(out_tile, q, ws_tensor[0, wsYBase + r * wsStride + o])
                q += 1
            if base + 32 <= yTotal:
                pl.store(y_tensor, out_tile, [0, base])
            else:
                q = 0
                while base + q < yTotal:
                    y_tensor[0, base + q] = pl.getval(out_tile, q)
                    q += 1
            blk += blockNum


def _sp_g_zero_range(y_tensor, out_tile, linLo, linHi, yTotal):
    """Zero aligned blocks owned by this group; the caller handles the partial tail."""
    pl.expands(out_tile, 0.0)
    fullEnd = (pl.min(linHi, yTotal) // 32) * 32
    L = linLo
    while L < fullEnd:
        pl.store(y_tensor, out_tile, [0, L])
        L += 32


def _sp_g_zero_row(y_tensor, out_tile, rowLin, rowElems):
    """Stage an inactive row in linear order, storing each completed output block once."""
    o = rowLin
    end = rowLin + rowElems
    while o < end:
        cLane = o - (o // 32) * 32
        pl.setval(out_tile, cLane, 0.0)
        if cLane == 31:
            pl.store(y_tensor, out_tile, [0, (o // 32) * 32])
        o += 1


def _sparse_h_path_g(grads, y, tiling):
    """Form-G: NHWC rows with multiple channels, using group-owned output blocks.
    Reuse per-column W contraction to keep channels independent; no barrier is needed."""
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
    rowElems = tiling.rowElems
    rowsTotal = tiling.rowsTotal
    grpRows = tiling.groupRows
    wExt = tiling.wExt
    yTotal = tiling.lenN * tiling.lenC * tiling.lenSrcH * tiling.lenSrcW
    chunks = (wExt + SEP_CHUNK - 1) // SEP_CHUNK
    numGroups = (rowsTotal + grpRows - 1) // grpRows

    blockNum = pl.get_block_num()
    coreId = pl.get_block_idx()
    grpFactor = numGroups // blockNum
    grpTail = numGroups - grpFactor * blockNum
    grpNum = grpFactor + pl.min(pl.max(grpTail - coreId, 0), 1)
    grpStart = coreId * grpFactor + pl.min(coreId, grpTail)

    (
        t_group,
        out_tile,
        y_slice,
        b_col,
        iota_t,
        iota_den,
        y_acc,
        tmp_p,
        tmp_sel,
        mask_pred,
    ) = _sep_tiles()

    with pl.section_vector():
        _sep_init_lanes(iota_t, iota_den, tiling)
        endAll = rowsTotal * rowElems
        gi = grpStart
        while gi < grpStart + grpNum:
            rowBase = gi * grpRows
            rowCount = pl.min(grpRows, rowsTotal - rowBase)
            # group activity: does any row of this group have a nonzero H tent?
            anyAct = 0
            r = 0
            while r < rowCount:
                hQ, _gQ = _sep_row_decomp(tiling, rowBase + r)
                if _sp_h_active(tiling, hQ) == 1:
                    anyAct = 1
                r += 1
            if anyAct == 0:
                _sp_g_zero_range(
                    y_tensor,
                    out_tile,
                    rowBase * rowElems,
                    (rowBase + rowCount) * rowElems,
                    yTotal,
                )
            else:
                r = 0
                while r < rowCount:
                    row = rowBase + r
                    h, gRowBase = _sep_row_decomp(tiling, row)
                    rowLin = row * rowElems
                    if _sp_h_active(tiling, h) == 1:
                        _sep_h_contract(
                            t_group,
                            grads_tensor,
                            tiling,
                            h,
                            gRowBase,
                            -1,
                            tiling.lenDesH,
                        )
                        k = 0
                        while k < chunks:
                            pl.set_validshape(t_group[k], [1, SEP_TB])
                            k += 1
                        pl.system.sync_src(
                            set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5
                        )
                        pl.system.sync_dst(
                            set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.S, event_id=5
                        )
                        _sep_w_contract(
                            t_group,
                            out_tile,
                            y_slice,
                            b_col,
                            iota_den,
                            y_acc,
                            tmp_p,
                            tmp_sel,
                            mask_pred,
                            y_tensor,
                            0,
                            rowLin,
                            0,
                            tiling.lenSrcW,
                            tiling,
                        )
                    else:
                        _sp_g_zero_row(y_tensor, out_tile, rowLin, rowElems)
                    r += 1
            myEnd = (rowBase + rowCount) * rowElems
            if myEnd == endAll:
                tail = (endAll // 32) * 32
                q = 0
                while q < 32:
                    if tail + q < endAll:
                        y_tensor[0, tail + q] = pl.getval(out_tile, q)
                    q += 1
            gi += 1
