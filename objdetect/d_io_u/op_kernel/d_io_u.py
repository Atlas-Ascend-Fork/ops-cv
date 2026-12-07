# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F821
# (io_dtype / trans / mode 由 PyPTO 在 codegen 阶段注入，静态检查器不可见)
"""DIoU forward kernel written in the PyPTO DSL.

Inputs  : bboxes[4, N], gtboxes[4, N]   (fp16 or fp32, ND)
Output  : overlap[1, N]                 (same dtype as input)

Attrs   : trans  0 -> [x1, y1, x2, y2]; 1 -> [cx, cy, w, h]
          is_cross is always false (one-to-one pairing); host rejects true.
          mode   0 -> iou (denominator = union); 1 -> iof (denominator = gtbox area)

Math (float32 internally, cast back to the io dtype on write):
    ratio = inter / den
    c2    = cw^2 + ch^2 + eps
    rho2  = ((x1+x2)-(gx1+gx2))^2/4 + ((y1+y2)-(gy1+gy2))^2/4
    diou  = ratio - rho2 / c2
with eps = 1e-9 added to the union / iof denominator and to c2, matching DIoUGrad.
"""

import inspect as _inspect
from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.runtime.opc import pypto_compile as _pto_compile
from pypto_pro.runtime.tilingkey import TilingKeyField

# Elements processed per iteration.  Reserved at 4 bytes/elem in the address table
# below, so an fp16 tile simply occupies the lower half of its slot and never
# overlaps the next tile.
TILE = 512
_SLOT = TILE * 4

_TILE_NAMES = [
    # GM<->UB staging tiles (depth 2, double buffered across loop iterations)
    "raw_bx_0",
    "raw_bx_1",
    "raw_by_0",
    "raw_by_1",
    "raw_bw_0",
    "raw_bw_1",
    "raw_bh_0",
    "raw_bh_1",
    "raw_gx_0",
    "raw_gx_1",
    "raw_gy_0",
    "raw_gy_1",
    "raw_gw_0",
    "raw_gw_1",
    "raw_gh_0",
    "raw_gh_1",
    "out_0",
    "out_1",
    # float32 working copies of the raw coordinates
    "bx",
    "by",
    "bw",
    "bh",
    "gx",
    "gy",
    "gw",
    "gh",
    # float32 derived box coordinates
    "x1",
    "y1",
    "x2",
    "y2",
    "gx1",
    "gy1",
    "gx2",
    "gy2",
    # float32 scratch / intermediate results
    "s0",
    "s1",
    "s2",
    "s3",
    "s4",
    "iw",
    "ih",
    "inter",
    "a1",
    "a2",
    "den",
    "ratio",
    "cw",
    "ch",
    "c2",
    "rho2",
    "dioterm",
    "diou",
]
A = {name: i * _SLOT for i, name in enumerate(_TILE_NAMES)}


@dataclass
class DIoUTiling:
    totalNum: int
    perCore: int


class DIoUTilingKey:
    trans = TilingKeyField(bits=1, values=[0, 1])
    mode = TilingKeyField(bits=1, values=[0, 1])


# Legacy header generation reads kernel.arch and rejects the shared driver's
# "3510" environment value. Pin its accepted alias only for that API; keep the
# newer toolkit's architecture selection unchanged.
_jit_arch_options = (
    {"arch": "a5"}
    if "arch" not in _inspect.signature(_pto_compile.generate_binary_headers).parameters
    else {}
)


@pl.jit(
    auto_mutex=True,
    tiling_key=DIoUTilingKey,
    datatype={"bboxes": "io_dtype"},
    **_jit_arch_options,
)
def d_io_u(
    bboxes: pl.Ptr[pl.DT_UINT8],
    gtboxes: pl.Ptr[pl.DT_UINT8],
    overlap: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: DIoUTiling,
):
    n = tiling.totalNum
    per = tiling.perCore

    bt = pl.make_tensor(
        pl.make_ptr(bboxes, dtype=io_dtype), [4, n], [n, 1], dtype=io_dtype
    )
    gt = pl.make_tensor(
        pl.make_ptr(gtboxes, dtype=io_dtype), [4, n], [n, 1], dtype=io_dtype
    )
    ot = pl.make_tensor(
        pl.make_ptr(overlap, dtype=io_dtype), [1, n], [n, 1], dtype=io_dtype
    )

    ity = pl.TileType(shape=[1, TILE], dtype=io_dtype, target_memory=pl.MemorySpace.Vec)
    f32 = pl.TileType(
        shape=[1, TILE], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
    )

    # Double-buffered staging groups (raw input rows + output row).
    raw_bx = pl.make_tile_group(
        type=ity, addrs=[A["raw_bx_0"], A["raw_bx_1"]], mutex_ids=[0, 1], depth=2
    )
    raw_by = pl.make_tile_group(
        type=ity, addrs=[A["raw_by_0"], A["raw_by_1"]], mutex_ids=[0, 1], depth=2
    )
    raw_bw = pl.make_tile_group(
        type=ity, addrs=[A["raw_bw_0"], A["raw_bw_1"]], mutex_ids=[0, 1], depth=2
    )
    raw_bh = pl.make_tile_group(
        type=ity, addrs=[A["raw_bh_0"], A["raw_bh_1"]], mutex_ids=[0, 1], depth=2
    )
    raw_gx = pl.make_tile_group(
        type=ity, addrs=[A["raw_gx_0"], A["raw_gx_1"]], mutex_ids=[0, 1], depth=2
    )
    raw_gy = pl.make_tile_group(
        type=ity, addrs=[A["raw_gy_0"], A["raw_gy_1"]], mutex_ids=[0, 1], depth=2
    )
    raw_gw = pl.make_tile_group(
        type=ity, addrs=[A["raw_gw_0"], A["raw_gw_1"]], mutex_ids=[0, 1], depth=2
    )
    raw_gh = pl.make_tile_group(
        type=ity, addrs=[A["raw_gh_0"], A["raw_gh_1"]], mutex_ids=[0, 1], depth=2
    )
    out_g = pl.make_tile_group(
        type=ity, addrs=[A["out_0"], A["out_1"]], mutex_ids=[0, 1], depth=2
    )

    # Single-slot float32 scratch groups.
    g_bx = pl.make_tile_group(type=f32, addrs=A["bx"], mutex_ids=[0], depth=1)
    g_by = pl.make_tile_group(type=f32, addrs=A["by"], mutex_ids=[0], depth=1)
    g_bw = pl.make_tile_group(type=f32, addrs=A["bw"], mutex_ids=[0], depth=1)
    g_bh = pl.make_tile_group(type=f32, addrs=A["bh"], mutex_ids=[0], depth=1)
    g_gx = pl.make_tile_group(type=f32, addrs=A["gx"], mutex_ids=[0], depth=1)
    g_gy = pl.make_tile_group(type=f32, addrs=A["gy"], mutex_ids=[0], depth=1)
    g_gw = pl.make_tile_group(type=f32, addrs=A["gw"], mutex_ids=[0], depth=1)
    g_gh = pl.make_tile_group(type=f32, addrs=A["gh"], mutex_ids=[0], depth=1)
    g_x1 = pl.make_tile_group(type=f32, addrs=A["x1"], mutex_ids=[0], depth=1)
    g_y1 = pl.make_tile_group(type=f32, addrs=A["y1"], mutex_ids=[0], depth=1)
    g_x2 = pl.make_tile_group(type=f32, addrs=A["x2"], mutex_ids=[0], depth=1)
    g_y2 = pl.make_tile_group(type=f32, addrs=A["y2"], mutex_ids=[0], depth=1)
    g_gx1 = pl.make_tile_group(type=f32, addrs=A["gx1"], mutex_ids=[0], depth=1)
    g_gy1 = pl.make_tile_group(type=f32, addrs=A["gy1"], mutex_ids=[0], depth=1)
    g_gx2 = pl.make_tile_group(type=f32, addrs=A["gx2"], mutex_ids=[0], depth=1)
    g_gy2 = pl.make_tile_group(type=f32, addrs=A["gy2"], mutex_ids=[0], depth=1)
    g_s0 = pl.make_tile_group(type=f32, addrs=A["s0"], mutex_ids=[0], depth=1)
    g_s1 = pl.make_tile_group(type=f32, addrs=A["s1"], mutex_ids=[0], depth=1)
    g_s2 = pl.make_tile_group(type=f32, addrs=A["s2"], mutex_ids=[0], depth=1)
    g_s3 = pl.make_tile_group(type=f32, addrs=A["s3"], mutex_ids=[0], depth=1)
    g_s4 = pl.make_tile_group(type=f32, addrs=A["s4"], mutex_ids=[0], depth=1)
    g_iw = pl.make_tile_group(type=f32, addrs=A["iw"], mutex_ids=[0], depth=1)
    g_ih = pl.make_tile_group(type=f32, addrs=A["ih"], mutex_ids=[0], depth=1)
    g_inter = pl.make_tile_group(type=f32, addrs=A["inter"], mutex_ids=[0], depth=1)
    g_a1 = pl.make_tile_group(type=f32, addrs=A["a1"], mutex_ids=[0], depth=1)
    g_a2 = pl.make_tile_group(type=f32, addrs=A["a2"], mutex_ids=[0], depth=1)
    g_den = pl.make_tile_group(type=f32, addrs=A["den"], mutex_ids=[0], depth=1)
    g_ratio = pl.make_tile_group(type=f32, addrs=A["ratio"], mutex_ids=[0], depth=1)
    g_cw = pl.make_tile_group(type=f32, addrs=A["cw"], mutex_ids=[0], depth=1)
    g_ch = pl.make_tile_group(type=f32, addrs=A["ch"], mutex_ids=[0], depth=1)
    g_c2 = pl.make_tile_group(type=f32, addrs=A["c2"], mutex_ids=[0], depth=1)
    g_rho2 = pl.make_tile_group(type=f32, addrs=A["rho2"], mutex_ids=[0], depth=1)
    g_dioterm = pl.make_tile_group(type=f32, addrs=A["dioterm"], mutex_ids=[0], depth=1)
    g_diou = pl.make_tile_group(type=f32, addrs=A["diou"], mutex_ids=[0], depth=1)

    block_start = pl.get_block_idx() * per
    with pl.section_vector():
        for col in pl.range(block_start, block_start + per, TILE):
            if col < n:
                valid = pl.min(pl.min(TILE, per - (col - block_start)), n - col)

                rb0 = raw_bx.next()
                pl.set_validshape(rb0, [1, valid])
                pl.load(rb0, bt, [0, col])
                rb1 = raw_by.next()
                pl.set_validshape(rb1, [1, valid])
                pl.load(rb1, bt, [1, col])
                rb2 = raw_bw.next()
                pl.set_validshape(rb2, [1, valid])
                pl.load(rb2, bt, [2, col])
                rb3 = raw_bh.next()
                pl.set_validshape(rb3, [1, valid])
                pl.load(rb3, bt, [3, col])
                rg0 = raw_gx.next()
                pl.set_validshape(rg0, [1, valid])
                pl.load(rg0, gt, [0, col])
                rg1 = raw_gy.next()
                pl.set_validshape(rg1, [1, valid])
                pl.load(rg1, gt, [1, col])
                rg2 = raw_gw.next()
                pl.set_validshape(rg2, [1, valid])
                pl.load(rg2, gt, [2, col])
                rg3 = raw_gh.next()
                pl.set_validshape(rg3, [1, valid])
                pl.load(rg3, gt, [3, col])

                t_bx = g_bx.next()
                t_by = g_by.next()
                t_bw = g_bw.next()
                t_bh = g_bh.next()
                t_gx = g_gx.next()
                t_gy = g_gy.next()
                t_gw = g_gw.next()
                t_gh = g_gh.next()
                if io_dtype == pl.DT_FP16:
                    pl.cast(t_bx, rb0)
                    pl.cast(t_by, rb1)
                    pl.cast(t_bw, rb2)
                    pl.cast(t_bh, rb3)
                    pl.cast(t_gx, rg0)
                    pl.cast(t_gy, rg1)
                    pl.cast(t_gw, rg2)
                    pl.cast(t_gh, rg3)
                else:
                    pl.add(t_bx, rb0, 0.0)
                    pl.add(t_by, rb1, 0.0)
                    pl.add(t_bw, rb2, 0.0)
                    pl.add(t_bh, rb3, 0.0)
                    pl.add(t_gx, rg0, 0.0)
                    pl.add(t_gy, rg1, 0.0)
                    pl.add(t_gw, rg2, 0.0)
                    pl.add(t_gh, rg3, 0.0)

                t_x1 = g_x1.next()
                t_y1 = g_y1.next()
                t_x2 = g_x2.next()
                t_y2 = g_y2.next()
                t_gx1 = g_gx1.next()
                t_gy1 = g_gy1.next()
                t_gx2 = g_gx2.next()
                t_gy2 = g_gy2.next()
                t_s0 = g_s0.next()
                t_s1 = g_s1.next()
                t_s2 = g_s2.next()
                t_s3 = g_s3.next()
                t_s4 = g_s4.next()
                t_iw = g_iw.next()
                t_ih = g_ih.next()
                t_inter = g_inter.next()
                t_a1 = g_a1.next()
                t_a2 = g_a2.next()
                t_den = g_den.next()
                t_ratio = g_ratio.next()
                t_cw = g_cw.next()
                t_ch = g_ch.next()
                t_c2 = g_c2.next()
                t_rho2 = g_rho2.next()
                t_dioterm = g_dioterm.next()
                t_diou = g_diou.next()

                if trans == 1:
                    pl.mul(t_s0, t_bw, 0.5)
                    pl.sub(t_x1, t_bx, t_s0)
                    pl.add(t_x2, t_bx, t_s0)
                    pl.mul(t_s0, t_bh, 0.5)
                    pl.sub(t_y1, t_by, t_s0)
                    pl.add(t_y2, t_by, t_s0)
                    pl.mul(t_s0, t_gw, 0.5)
                    pl.sub(t_gx1, t_gx, t_s0)
                    pl.add(t_gx2, t_gx, t_s0)
                    pl.mul(t_s0, t_gh, 0.5)
                    pl.sub(t_gy1, t_gy, t_s0)
                    pl.add(t_gy2, t_gy, t_s0)
                else:
                    pl.add(t_x1, t_bx, 0.0)
                    pl.add(t_y1, t_by, 0.0)
                    pl.add(t_x2, t_bw, 0.0)
                    pl.add(t_y2, t_bh, 0.0)
                    pl.add(t_gx1, t_gx, 0.0)
                    pl.add(t_gy1, t_gy, 0.0)
                    pl.add(t_gx2, t_gw, 0.0)
                    pl.add(t_gy2, t_gh, 0.0)

                # intersection
                pl.minimum(t_s0, t_x2, t_gx2)
                pl.maximum(t_s1, t_x1, t_gx1)
                pl.sub(t_s2, t_s0, t_s1)
                pl.relu(t_iw, t_s2)
                pl.minimum(t_s0, t_y2, t_gy2)
                pl.maximum(t_s1, t_y1, t_gy1)
                pl.sub(t_s2, t_s0, t_s1)
                pl.relu(t_ih, t_s2)
                pl.mul(t_inter, t_iw, t_ih)

                # areas
                pl.sub(t_s0, t_x2, t_x1)
                pl.sub(t_s1, t_y2, t_y1)
                pl.mul(t_a1, t_s0, t_s1)
                pl.sub(t_s2, t_gx2, t_gx1)
                pl.sub(t_s3, t_gy2, t_gy1)
                pl.mul(t_a2, t_s2, t_s3)

                # ratio = inter / denominator
                if mode == 0:
                    pl.add(t_s0, t_a1, t_a2)
                    pl.sub(t_s1, t_s0, t_inter)
                    pl.add(t_den, t_s1, 1e-9)
                else:
                    pl.add(t_den, t_a2, 1e-9)
                pl.div(t_ratio, t_inter, t_den)

                # closure-box diagonal c2
                pl.maximum(t_s0, t_x2, t_gx2)
                pl.minimum(t_s1, t_x1, t_gx1)
                pl.sub(t_cw, t_s0, t_s1)
                pl.maximum(t_s2, t_y2, t_gy2)
                pl.minimum(t_s3, t_y1, t_gy1)
                pl.sub(t_ch, t_s2, t_s3)
                pl.mul(t_s0, t_cw, t_cw)
                pl.mul(t_s1, t_ch, t_ch)
                pl.add(t_s2, t_s0, t_s1)
                pl.add(t_c2, t_s2, 1e-9)

                # centre distance squared rho2 = 0.25 * (dx^2 + dy^2)
                pl.add(t_s0, t_x1, t_x2)
                pl.add(t_s1, t_gx1, t_gx2)
                pl.sub(t_s2, t_s0, t_s1)
                pl.mul(t_s3, t_s2, t_s2)
                pl.add(t_s0, t_y1, t_y2)
                pl.add(t_s1, t_gy1, t_gy2)
                pl.sub(t_s2, t_s0, t_s1)
                pl.mul(t_s4, t_s2, t_s2)
                pl.add(t_s0, t_s3, t_s4)
                pl.mul(t_rho2, t_s0, 0.25)
                pl.div(t_dioterm, t_rho2, t_c2)
                pl.sub(t_diou, t_ratio, t_dioterm)

                otile = out_g.next()
                pl.set_validshape(otile, [1, valid])
                if io_dtype == pl.DT_FP16:
                    pl.cast(otile, t_diou, mode=pl.RoundMode.CAST_RINT)
                else:
                    pl.add(otile, t_diou, 0.0)
                pl.store(ot, otile, [0, col])
