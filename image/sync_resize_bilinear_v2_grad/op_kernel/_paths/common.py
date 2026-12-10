# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SEP/SP 各分支共用的 UB 地址常量、tile 声明辅助与 tent/布局小函数。"""

import pypto_pro.language as pl


# Fictional static tensor extent for the GM views.
# Any power-of-two below 2^31 works; the value never reaches address math.
FICTIONAL_EXTENT = 1073741824  # 2^30


# Separable T chunks keep 128 overlap lanes for contiguous NHWC channel runs.
SEP_TB = 2176
# Aligned GM-load window lanes: TB + 8 (a whole 32 B skew slack), so every
# pl.load base offset is 32-byte aligned — the JIT path also tolerates
# unaligned bases, but the binary (OPC) path is kept on aligned ones.
SEP_LOAD = 2184
# Max T chunks per row (host gate: wExt <= 20480); the group carries two
# extra slots: the streaming G window (axpy accumulates, so the load target
# must not be the accumulator itself) and the aligned-load staging window.
SEP_T_SLOTS = 10
SEP_T_GROUP_DEPTH = SEP_T_SLOTS + 2
# Vector lane width for the W-contraction (fp32).
SEP_LANES = 128
# T chunk data lanes (window step).
SEP_CHUNK = 2048
# UB regions: T slots [0, 0x19800), output at 0x19800, small tiles/mask from 0x19A00.
SEP_ADDR_T = 0x0000
SEP_ADDR_OUT = 0x19800
SEP_ADDR_SMALL = 0x19A00
SEP_ADDR_MASK = 0x1A800
SEP_T_MUTEX_IDS = [0] * SEP_T_GROUP_DEPTH
SEP_SMALL_MUTEX_IDS = [2] * 7


# Sparse FP32 tiles require 32 B leading-stride alignment; 1-wide tiles use ColMajor.
SP_LANES = 128
# w-group widths (compile-time tile shapes; runtime branch picks by W0).
SP_G8 = 8
SP_G32 = 32
# Sparse and separable UB regions overlap only in mutually exclusive paths.
# Keep sparse tile bases 512 B aligned, including narrow tiles.
SP_ADDR_2D = 0x1000
SP_ADDR_MASK = 0x21000
SP_ADDR_SMALL = 0x25000
SP_ADDR_WVEC = 0x25800
SP_ADDR_IOTAG = 0x25A00
SP_ADDR_YC = 0x25C00
SP_ADDR_YACCY = 0x25E00
SP_ADDR_YCY = 0x26000
SP_ADDR_OUT = 0x26200
SP_ADDR_MASK1 = 0x26400
SP_ADDR_MASK_Z2 = 0x22000  # Form-Z/Form-T second lane mask ([8,128] UINT8, free gap)
SP_ADDR_OUT8 = 0x26600  # Form-T 8-row (32 B) y staging tile ([1,8])
SP_ADDR_HS = 0x26800  # Form-W H-sum lane vector ([1,128] FP32)
SP_ADDR_HROW = 0x26A00  # Form-W de-skewed grads row ([1,128] FP32)
SP_ADDR_HBIG = 0x26C00  # Form-W aligned load window ([1,136] FP32)
SP_ADDR_HOUT = 0x26E00  # Form-W 8-column (32 element) y staging tile ([1,32])
SP_2D_MUTEX_Z = [0] * 5  # Form-Z [8,128] group: g2d/p_acc/tmp2d/l2d/zeros2d
SP_2D_MUTEX_T = [0] * 6  # Form-T [8,128] group: g2d/p_acc/w2d/tmp2d/l2d/zeros2d
# Keep mutex lists at module scope so packaging scanners can resolve their values.
SP_2D_MUTEX_X = [0] * 8  # Form-X [G,128] group:
# t2d/cnum2d/tent2d/p2d/p_acc/zeros2d/wBase2d/wMat2d
SP_2D_MUTEX_Y = [0] * 5  # Form-Y [128,32] group: g2d/T2d/tmp2d/zeros2dY/rowIdx2d
SP_SMALL_MUTEX_IDS = [2] * 4  # Form-X small [1,128] group: g_win/t_vec/iota/v_vec


# Inline helpers accept positional arguments only.
# Keep pl.make_tensor in path bodies: helper-created GM views lose pointer bindings.
def _sp_tile(shape, dtype, addr, mutex):
    """Single-member Vec tile group."""
    return pl.make_tile_group(
        type=pl.TileType(shape=shape, dtype=dtype), addrs=addr, mutex_ids=mutex
    ).current()


def _sp_group(shape, dtype, addr, mutex):
    """Multi-member Vec tile group (caller indexes the members)."""
    return pl.make_tile_group(
        type=pl.TileType(shape=shape, dtype=dtype), addrs=addr, mutex_ids=mutex
    )


def _h_tent_pre(tiling, h):
    """Return the first candidate input row, tent upper bound and clamped coordinate cap."""
    stepH = pl.max(tiling.numStepH, 1)
    diffH = (h - 1) * tiling.denH - tiling.numBaseH
    inYStart = pl.max((diffH + stepH) // stepH, 0)
    return inYStart, (h + 1) * tiling.denH, (tiling.lenSrcH - 1) * tiling.denH


def _sp_h_active(tiling, h):
    """1 iff output row h has any nonzero H-tent weight (exact integer form)."""
    inYStart, hEnd, capH = _h_tent_pre(tiling, h)
    if inYStart >= tiling.lenDesH:
        return 0
    numH = tiling.numBaseH + inYStart * tiling.numStepH
    if numH > hEnd:
        return 0
    cnumH = pl.min(pl.max(numH, 0), capH)
    distH = pl.max(cnumH - h * tiling.denH, h * tiling.denH - cnumH)
    if distH < tiling.denH:
        return 1
    return 0


def _sep_row_decomp(tiling, row):
    """Map a layout-dependent output row to (h, grads-row base)."""
    if tiling.isNHWC == 1:
        # row = n*H0 + h
        n = row // tiling.lenSrcH
        h = row - n * tiling.lenSrcH
        gRowBase = n * tiling.lenDesH * tiling.wExt
    else:
        # row = ((n*C + c)*H0 + h)
        tmp = row
        h = tmp % tiling.lenSrcH
        tmp = tmp // tiling.lenSrcH
        c = tmp % tiling.lenC
        n = tmp // tiling.lenC
        gRowBase = (n * tiling.lenC + c) * tiling.lenDesH * tiling.lenDesW
    return h, gRowBase
