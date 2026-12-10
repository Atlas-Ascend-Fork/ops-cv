# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F821
# (PyPTO DSL injects compile-time constants such as Trans/Mode/io_dtype into
#  @pl.vector_function/@pl.jit bodies at codegen time; static checkers cannot see them)

"""GIoU kernel -- pairwise Generalized IoU metric (op_kernel/g_io_u.py).

Computes, for each paired bboxes[i] / gtboxes[i] with (4, N) row-major layout:

    overlap[i] = I / (D + eps) - (Ac - D) / (Ac + eps),   eps = 1e-9

  * I  = intersection area = max(ix1-ix0, 0) * max(iy1-iy0, 0)
  * Ac = minimal enclosing box area
  * D  = mode="iou": union U = Ab + Ag - I; mode="iof": gt foreground area Ag
  * trans=True: rows are (xc, yc, w, h), converted to corners in-kernel (fp32)

Numerical contract (aligned with the reverse operator g_io_u_grad, whose golden is
torchvision.ops.generalized_box_iou_loss(reduction="none", eps=1e-9)):

  * eps = 1e-9 on both denominators
  * fp16 inputs are widened to fp32 at tile level (pl.cast CAST_NONE, exact), all
    arithmetic is fp32, and the result is narrowed back with pl.cast CAST_RINT
    (round-to-nearest-even) -- the production pattern used by ops-math pdist
  * negative intersection widths/heights are clamped to 0

Implementation (TILE_N=128 columns per tile, double-buffered tile groups):

  * one VF entry (giou_core_vf) operates on fp32 tiles only; it is called twice
    per tile (64-lane chunks at off=0 / off=64)
  * the fp16 instance converts input tiles fp16->fp32 and output tile fp32->fp16
    with pl.cast, so no version-specific fp16 register packing is needed
  * multi-core grid-stride over ceil(N / TILE_N) tiles; tail tiles are masked
    via set_validshape and pl.store only writes the valid columns
  * TilingKey encodes Trans(bit0) x Mode(bit1); datatype specialization selects
    the fp16 / fp32 instance via io_dtype
"""

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
from pypto_pro.runtime.tilingkey import TilingKeyField

# ================================================================
#  Tile dimensions and constants
# ================================================================
TILE_N = 128  # columns per tile = two 64-lane fp32 VF registers (chunk 0/1)

# ================================================================
#  UB(Vec) addresses (32B aligned; fp32 / fp16 instance tables are disjoint)
# ================================================================
# fp32 instance ([4,128] = 2KB per slot; 3 groups = 0x2400)
VA_B32 = 0x0000  # b32_group   [4,128] FP32 2048B x2 -> 0x1000
VA_G32 = 0x1000  # g32_group   [4,128] FP32 2048B x2 -> 0x2000
VA_OUT32 = 0x2000  # out32_group [1,128] FP32  512B x2 -> 0x2400
# fp16 instance (starts at 0x4000, disjoint from the fp32 table; 6 groups = 0x3600)
VA_B16 = 0x4000  # b16_group   [4,128] FP16 1024B x2 -> 0x4800
VA_G16 = 0x4800  # g16_group   [4,128] FP16 1024B x2 -> 0x5000
VA_B32H = 0x5000  # b32_group   [4,128] FP32 2048B x2 -> 0x6000 (cast destination)
VA_G32H = 0x6000  # g32_group   [4,128] FP32 2048B x2 -> 0x7000 (cast destination)
VA_OUT32H = 0x7000  # out32_group [1,128] FP32  512B x2 -> 0x7400 (VF output)
VA_OUT16 = 0x7400  # out16_group [1,128] FP16  256B x2 -> 0x7600 (cast destination)

# Denominator eps: identical to g_io_u_grad EPS=1e-9 (torchvision loss eps)
EPS = 1e-9


# ================================================================
#  Tiling data (filled by host tiling; consumed by the kernel)
# ================================================================
@dataclass
class GIoUTiling:
    totalElements: int  # N = bboxes.shape[1] == gtboxes.shape[1]


# ================================================================
#  TilingKey: Trans(bit0) x Mode(bit1), encoded host-side by GET_TPL_TILING_KEY
# ================================================================
class GIoUTilingKey:
    Trans = TilingKeyField(
        bits=1, values=[0, 1]
    )  # 0 = corner xyxy rows, 1 = center cxcywh rows
    Mode = TilingKeyField(
        bits=1, values=[0, 1]
    )  # 0 = "iou" (union), 1 = "iof" (gt area)


# ================================================================
#  VF compute function (fp32 domain only)
#
#  Trans / Mode (TilingKey constants) fold at the instantiation call site, so
#  each (trans, mode) combination compiles only its surviving instruction chain.
# ================================================================


@pl.vector_function
def giou_core_vf(b32_tile, g32_tile, out32_tile, off: pl.DT_INT64):
    """Compute one 64-lane chunk of GIoU on fp32 tiles.

    b32_tile / g32_tile: [4, TILE_N] fp32 tiles holding the box coordinates.
    out32_tile: [1, TILE_N] fp32 tile receiving the metric.
    off: element offset of this 64-lane chunk inside the tile (0 or 64).
    """
    preg = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    b_x = vf.load_align(b32_tile, 0 * TILE_N + off)
    b_y = vf.load_align(b32_tile, 1 * TILE_N + off)
    b_w = vf.load_align(b32_tile, 2 * TILE_N + off)
    b_h = vf.load_align(b32_tile, 3 * TILE_N + off)
    g_x = vf.load_align(g32_tile, 0 * TILE_N + off)
    g_y = vf.load_align(g32_tile, 1 * TILE_N + off)
    g_w = vf.load_align(g32_tile, 2 * TILE_N + off)
    g_h = vf.load_align(g32_tile, 3 * TILE_N + off)
    if Trans == 1:
        # (xc, yc, w, h) -> corners; multiply by 0.5 first (power of two, exact in
        # fp32) then add/sub, matching torchvision's upcast cxcywh->xyxy chain
        half_r = vf.full(0.5, preg, dtype=pl.DT_FP32)
        b_hw = vf.mul(b_w, half_r, preg)
        b_hh = vf.mul(b_h, half_r, preg)
        g_hw = vf.mul(g_w, half_r, preg)
        g_hh = vf.mul(g_h, half_r, preg)
        b_x0 = vf.sub(b_x, b_hw, preg)
        b_x1 = vf.add(b_x, b_hw, preg)
        b_y0 = vf.sub(b_y, b_hh, preg)
        b_y1 = vf.add(b_y, b_hh, preg)
        g_x0 = vf.sub(g_x, g_hw, preg)
        g_x1 = vf.add(g_x, g_hw, preg)
        g_y0 = vf.sub(g_y, g_hh, preg)
        g_y1 = vf.add(g_y, g_hh, preg)
    else:
        b_x0 = b_x
        b_y0 = b_y
        b_x1 = b_w
        b_y1 = b_h
        g_x0 = g_x
        g_y0 = g_y
        g_x1 = g_w
        g_y1 = g_h
    # Box areas: (x2-x1)*(y2-y1) in torchvision evaluation order (assignment form)
    b_wd = vf.sub(b_x1, b_x0, preg)
    b_ht = vf.sub(b_y1, b_y0, preg)
    b_area = vf.mul(b_wd, b_ht, preg)
    g_wd = vf.sub(g_x1, g_x0, preg)
    g_ht = vf.sub(g_y1, g_y0, preg)
    g_area = vf.mul(g_wd, g_ht, preg)
    # Intersection box: max(left edges) / min(right edges); negative extent clamps to 0
    ix0 = vf.max(b_x0, g_x0, preg)
    iy0 = vf.max(b_y0, g_y0, preg)
    ix1 = vf.min(b_x1, g_x1, preg)
    iy1 = vf.min(b_y1, g_y1, preg)
    ixw = vf.sub(ix1, ix0, preg)
    iyh = vf.sub(iy1, iy0, preg)
    iw = vf.relu(ixw, preg)
    ih = vf.relu(iyh, preg)
    inter = vf.mul(iw, ih, preg)
    # Minimal enclosing box
    ox0 = vf.min(b_x0, g_x0, preg)
    oy0 = vf.min(b_y0, g_y0, preg)
    ox1 = vf.max(b_x1, g_x1, preg)
    oy1 = vf.max(b_y1, g_y1, preg)
    ow = vf.sub(ox1, ox0, preg)
    oh = vf.sub(oy1, oy0, preg)
    enclose = vf.mul(ow, oh, preg)
    # Denominator D: iou mode = union (Ab + Ag - I, torchvision order); iof mode = Ag
    if Mode == 0:
        b_plus_g = vf.add(b_area, g_area, preg)
        denom = vf.sub(b_plus_g, inter, preg)
    else:
        denom = g_area
    # eps on the denominators (aligned with torchvision loss and g_io_u_grad EPS=1e-9)
    denom_e = vf.adds(denom, EPS, preg)
    enclose_e = vf.adds(enclose, EPS, preg)
    iou_term = vf.div(inter, denom_e, preg)
    pen_num = vf.sub(enclose, denom, preg)
    penalty = vf.div(pen_num, enclose_e, preg)
    y = vf.sub(iou_term, penalty, preg)
    vf.store_align(out32_tile, y, preg, off)


# ================================================================
#  Kernel
# ================================================================


@pl.jit(
    auto_mutex=True,
    arch="a5",
    tiling_key=GIoUTilingKey,
    datatype={"bboxes": "io_dtype", "gtboxes": "io_dtype", "overlap": "io_dtype"},
)
def g_io_u(
    bboxes: pl.Ptr[pl.DT_UINT8],
    gtboxes: pl.Ptr[pl.DT_UINT8],
    overlap: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: GIoUTiling,
):
    """GIoU main kernel (the @pl.jit function name matches the op file name).

    bboxes/gtboxes: (4, N) GM (fp16 or fp32, ND row-major); overlap: (1, N) GM (same dtype).
    workspace: unused; kept only for the AscendC opc ABI (inputs -> outputs -> workspace ->
    tiling, see pdist / dense_lightning_indexer_softmax_lse_v2).
    io_dtype is the datatype-specialization compile-time constant: the
    if io_dtype == pl.DT_FP16 branch folds at parse time, so each dtype instance
    compiles only its own tile groups and UB address table.
    """
    N = tiling.totalElements
    tensor_b = pl.make_tensor(bboxes, [4, N], dtype=io_dtype)
    tensor_g = pl.make_tensor(gtboxes, [4, N], dtype=io_dtype)
    tensor_o = pl.make_tensor(overlap, [1, N], dtype=io_dtype)

    with pl.section_vector():
        core_id = pl.get_block_idx()
        # Under opc delivery blockDim may count tsch blocks (MIX); multiplying by the
        # subblock count yields the real vector-core count. For AIV_ONLY
        # get_subblock_num() == 1, so both forms reduce to plain blockDim semantics.
        num_cores = pl.get_block_num() * pl.get_subblock_num()
        tiles = (N + TILE_N - 1) // TILE_N
        if io_dtype == pl.DT_FP16:
            # ===== fp16 instance: tile-level cast in/out, fp32 compute =====
            b16_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, TILE_N],
                    dtype=pl.DT_FP16,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[VA_B16, VA_B16 + 0x400],
                mutex_ids=[0, 1],
            )
            g16_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, TILE_N],
                    dtype=pl.DT_FP16,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[VA_G16, VA_G16 + 0x400],
                mutex_ids=[2, 3],
            )
            b32_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, TILE_N],
                    dtype=pl.DT_FP32,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[VA_B32H, VA_B32H + 0x800],
                mutex_ids=[4, 5],
            )
            g32_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, TILE_N],
                    dtype=pl.DT_FP32,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[VA_G32H, VA_G32H + 0x800],
                mutex_ids=[6, 7],
            )
            out32_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, TILE_N],
                    dtype=pl.DT_FP32,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[VA_OUT32H, VA_OUT32H + 0x200],
                mutex_ids=[8, 9],
            )
            out16_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, TILE_N],
                    dtype=pl.DT_FP16,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[VA_OUT16, VA_OUT16 + 0x100],
                mutex_ids=[10, 11],
            )

            for t in pl.range(core_id, tiles, num_cores):
                col = t * TILE_N
                vc = pl.min(TILE_N, N - col)
                b16_slot = b16_group.next()
                pl.set_validshape(b16_slot, [4, vc])
                pl.load(b16_slot, tensor_b, [0, col])
                g16_slot = g16_group.next()
                pl.set_validshape(g16_slot, [4, vc])
                pl.load(g16_slot, tensor_g, [0, col])
                b32_slot = b32_group.next()
                pl.set_validshape(b32_slot, [4, vc])
                g32_slot = g32_group.next()
                pl.set_validshape(g32_slot, [4, vc])
                # Tile-level widen fp16 -> fp32 (CAST_NONE is exact)
                pl.cast(b32_slot, b16_slot, mode=pl.RoundMode.CAST_NONE)
                pl.cast(g32_slot, g16_slot, mode=pl.RoundMode.CAST_NONE)
                out32_slot = out32_group.next()
                pl.set_validshape(out32_slot, [1, vc])
                giou_core_vf(b32_slot, g32_slot, out32_slot, 0)
                giou_core_vf(b32_slot, g32_slot, out32_slot, 64)
                out16_slot = out16_group.next()
                pl.set_validshape(out16_slot, [1, vc])
                # Tile-level narrow fp32 -> fp16 (CAST_RINT = round-to-nearest-even)
                pl.cast(out16_slot, out32_slot, mode=pl.RoundMode.CAST_RINT)
                pl.store(tensor_o, out16_slot, [0, col])
        else:
            # ===== fp32 instance =====
            b32_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, TILE_N],
                    dtype=pl.DT_FP32,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[VA_B32, VA_B32 + 0x800],
                mutex_ids=[0, 1],
            )
            g32_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, TILE_N],
                    dtype=pl.DT_FP32,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[VA_G32, VA_G32 + 0x800],
                mutex_ids=[2, 3],
            )
            out32_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, TILE_N],
                    dtype=pl.DT_FP32,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[VA_OUT32, VA_OUT32 + 0x200],
                mutex_ids=[4, 5],
            )

            for t in pl.range(core_id, tiles, num_cores):
                col = t * TILE_N
                vc = pl.min(TILE_N, N - col)
                b32_slot = b32_group.next()
                pl.set_validshape(b32_slot, [4, vc])
                pl.load(b32_slot, tensor_b, [0, col])
                g32_slot = g32_group.next()
                pl.set_validshape(g32_slot, [4, vc])
                pl.load(g32_slot, tensor_g, [0, col])
                out32_slot = out32_group.next()
                pl.set_validshape(out32_slot, [1, vc])
                giou_core_vf(b32_slot, g32_slot, out32_slot, 0)
                giou_core_vf(b32_slot, g32_slot, out32_slot, 64)
                pl.store(tensor_o, out32_slot, [0, col])
