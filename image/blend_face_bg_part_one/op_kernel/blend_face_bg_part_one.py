#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# NOTE: Portions of this code were AI-generated and have been
# technically reviewed for functional accuracy and security

# ruff: noqa: F821
"""BlendFaceBgPartOne — PyPTO-Pro kernel.

Accumulate one face rectangle into a background accumulation buffer. For every
face pixel ``(r, x)`` and channel ``c`` (C = 3), with ``m = face_mask[r, x, 0]``
and ``dst_row = r + top``, ``dst_col = left + x``:

    acc_face_out[dst_row, dst_col, c] += face_img[r, x, c] * m
    acc_mask_out[dst_row, dst_col, c] += m
    max_mask_out[dst_row, dst_col, c] = max(max_mask_out[dst_row, dst_col, c], m)

The three outputs are in-place accumulators bound to the corresponding input
tensors (same OpDef/REG_OP names). Pixels outside the rectangle keep their
previous bits.

Offline (OPC) build notes:
  * every tensor parameter is ``pl.Ptr``; the logical 2D views are rebuilt in the
    body from the generated TilingData (``h/w/h_out/w_out``), because the offline
    framework passes only tensor/workspace/tiling pointers;
  * ``ImgDtype`` (0 = float32, 1 = uint8) and ``Block`` (512/1024/2048 pixels per
    work item) are compile-time tiling-key fields; the host tiling fills the same
    schema through the generated ``GET_TPL_TILING_KEY`` header;
  * the kernel writes the in-place output pointers only; the accumulator input
    slots are kept in the ABI but are not read.

Implementation plan (per vector worker, per work item = one row segment):
  * both the face row and the output row segment are contiguous in GM, so each
    chunk is one contiguous load/store per tensor;
  * the mask row is loaded once and the per-lane channel mask
    ``m3[g] = mask[g // 3]`` is rebuilt with a tile gather whose index register
    is produced by ``(g + lane) * 43691 >> 17`` (exact floor division by 3 for
    the supported lane range);
  * float32 images are loaded directly; uint8 images are widened with the
    verified ``UNPK4 -> bit_cast(INT32) -> astype(FP32)`` chain;
  * the three accumulators are read from and written back to the in-place GM
    buffers.

Peak UB: ``12 * Block`` (image) + ``4 * Block`` (mask) + ``36 * Block`` (three
FP32 accumulator tiles) bytes = 104 KiB at Block = 2048. There is no GM
workspace.
"""

import inspect as _inspect
from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
from pypto_pro.runtime.opc import pypto_compile as _pto_compile
from pypto_pro.runtime.tilingkey import TilingKeyField

FP32 = pl.DT_FP32
I32 = pl.DT_INT32
U32 = pl.DT_UINT32
VEC = pl.MemorySpace.Vec

# Face pixels handled by one work item; the host picks the smallest capacity
# that covers one row. A wider row splits into several work items.
BLOCK_CHOICES = (512, 1024, 2048)
# Exact floor(n / 3) for 0 <= n < 131072: (n * 43691) >> 17.
DIV3_MAGIC = 43691
DIV3_SHIFT = 17

_IMG_FP32 = 0
_IMG_U8 = 1

# Fixed UB slots sized for the largest block: one face-image tile, one mask tile
# and three FP32 accumulator tiles. Every slot is 32-byte aligned.
_ADDR_IMG = 0x0000
_ADDR_MASK = 0x6000
_ADDR_ACC_FACE = 0x8000
_ADDR_ACC_MASK = 0xE000
_ADDR_MAX_MASK = 0x14000


@dataclass
class BlendFaceBgPartOneTiling:
    """Runtime extents shared by host tiling and the kernel (generated as C++)."""

    h: int
    w: int
    h_out: int
    w_out: int


class BlendFaceBgPartOneTilingKey:
    """Compile-time specializations: face image dtype and chunk capacity."""

    ImgDtype = TilingKeyField(bits=1, values=[_IMG_FP32, _IMG_U8])
    Block = TilingKeyField(bits=2, values=list(BLOCK_CHOICES))


@pl.vector_function
def _blend_fp32(img_tile, mask_tile, accf_tile, accm_tile, maxm_tile, active):
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    for g in pl.range(0, active, 64):
        pm = vf.update_mask(pl.min(64, active - g), dtype=FP32)
        lane = vf.arange(0, dtype=U32)
        scaled = vf.adds(lane, g, pu)
        scaled = vf.muls(scaled, pl.const(43691, U32), pu)  # DIV3_MAGIC
        floor3 = vf.shift_right(scaled, DIV3_SHIFT, pu)
        idx = floor3
        m3 = vf.gather(mask_tile, idx, pm)
        img = vf.load_align(img_tile, g)
        prod = vf.mul(img, m3, pm)
        base_f = vf.load_align(accf_tile, g)
        next_f = vf.add(base_f, prod, pm)
        base_m = vf.load_align(accm_tile, g)
        next_m = vf.add(base_m, m3, pm)
        base_x = vf.load_align(maxm_tile, g)
        next_x = vf.max(base_x, m3, pm)
        vf.store_align(accf_tile, next_f, pm, g)
        vf.store_align(accm_tile, next_m, pm, g)
        vf.store_align(maxm_tile, next_x, pm, g)


@pl.vector_function
def _blend_u8(img_tile, mask_tile, accf_tile, accm_tile, maxm_tile, active):
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=U32)
    for g in pl.range(0, active, 64):
        pmi = vf.update_mask(pl.min(64, active - g), dtype=I32)
        raw = vf.load_align(img_tile, g, dist=pl.LoadDist.UNPK4)
        integers = vf.bit_cast(raw, dtype=I32)
        img = vf.astype(integers, pmi, dtype=FP32)
        pm = vf.update_mask(pl.min(64, active - g), dtype=FP32)
        lane = vf.arange(0, dtype=U32)
        scaled = vf.adds(lane, g, pu)
        scaled = vf.muls(scaled, pl.const(43691, U32), pu)  # DIV3_MAGIC
        floor3 = vf.shift_right(scaled, DIV3_SHIFT, pu)
        idx = floor3
        m3 = vf.gather(mask_tile, idx, pm)
        prod = vf.mul(img, m3, pm)
        base_f = vf.load_align(accf_tile, g)
        next_f = vf.add(base_f, prod, pm)
        base_m = vf.load_align(accm_tile, g)
        next_m = vf.add(base_m, m3, pm)
        base_x = vf.load_align(maxm_tile, g)
        next_x = vf.max(base_x, m3, pm)
        vf.store_align(accf_tile, next_f, pm, g)
        vf.store_align(accm_tile, next_m, pm, g)
        vf.store_align(maxm_tile, next_x, pm, g)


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
    tiling_key=BlendFaceBgPartOneTilingKey,
    **_jit_arch_options,
)
def blend_face_bg_part_one(
    face_img: pl.Ptr[pl.DT_UINT8],
    face_rect: pl.Ptr[I32],
    face_mask: pl.Ptr[FP32],
    acc_face: pl.Ptr[FP32],
    acc_mask: pl.Ptr[FP32],
    max_mask: pl.Ptr[FP32],
    acc_face_out: pl.Ptr[FP32],
    acc_mask_out: pl.Ptr[FP32],
    max_mask_out: pl.Ptr[FP32],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: BlendFaceBgPartOneTiling,
):
    lanes = Block * 3
    if ImgDtype == _IMG_FP32:
        img_dtype = pl.DT_FP32
    else:
        img_dtype = pl.DT_UINT8
    w3 = tiling.w * 3
    w3o = tiling.w_out * 3

    img = pl.make_tensor(face_img, [tiling.h, w3], dtype=img_dtype)
    rect = pl.make_tensor(face_rect, [4], dtype=I32)
    mask = pl.make_tensor(face_mask, [tiling.h, tiling.w], dtype=FP32)
    accf = pl.make_tensor(acc_face_out, [tiling.h_out, w3o], dtype=FP32)
    accm = pl.make_tensor(acc_mask_out, [tiling.h_out, w3o], dtype=FP32)
    maxm = pl.make_tensor(max_mask_out, [tiling.h_out, w3o], dtype=FP32)

    g_img = pl.make_tile_group(
        type=pl.TileType(shape=[1, lanes], dtype=img_dtype, target_memory=VEC),
        addrs=_ADDR_IMG,
        mutex_ids=[0],
        depth=1,
    )
    g_mask = pl.make_tile_group(
        type=pl.TileType(shape=[1, Block], dtype=FP32, target_memory=VEC),
        addrs=_ADDR_MASK,
        mutex_ids=[1],
        depth=1,
    )
    g_accf = pl.make_tile_group(
        type=pl.TileType(shape=[1, lanes], dtype=FP32, target_memory=VEC),
        addrs=_ADDR_ACC_FACE,
        mutex_ids=[2],
        depth=1,
    )
    g_accm = pl.make_tile_group(
        type=pl.TileType(shape=[1, lanes], dtype=FP32, target_memory=VEC),
        addrs=_ADDR_ACC_MASK,
        mutex_ids=[3],
        depth=1,
    )
    g_maxm = pl.make_tile_group(
        type=pl.TileType(shape=[1, lanes], dtype=FP32, target_memory=VEC),
        addrs=_ADDR_MAX_MASK,
        mutex_ids=[4],
        depth=1,
    )

    with pl.section_vector():
        t_img = g_img.next()
        t_mask = g_mask.next()
        t_accf = g_accf.next()
        t_accm = g_accm.next()
        t_maxm = g_maxm.next()

        left = pl.getval(rect, 0)
        top = pl.getval(rect, 1)
        chunks = (w3 + lanes - 1) // lanes
        total = tiling.h * chunks

        for i in pl.range(pl.get_block_idx(), total, pl.get_block_num()):
            row = i // chunks
            chunk = i % chunks
            col = chunk * lanes
            mask_col = chunk * Block
            active = pl.min(lanes, w3 - col)
            mask_active = active // 3

            pl.set_validshape(t_img, [1, active])
            pl.set_validshape(t_mask, [1, mask_active])
            pl.set_validshape(t_accf, [1, active])
            pl.set_validshape(t_accm, [1, active])
            pl.set_validshape(t_maxm, [1, active])
            pl.load(t_img, img, [row, col])
            pl.load(t_mask, mask, [row, mask_col])

            out_row = row + top
            out_col = left * 3 + col
            pl.load(t_accf, accf, [out_row, out_col])
            pl.load(t_accm, accm, [out_row, out_col])
            pl.load(t_maxm, maxm, [out_row, out_col])

            if ImgDtype == _IMG_FP32:
                _blend_fp32(t_img, t_mask, t_accf, t_accm, t_maxm, active)
            else:
                _blend_u8(t_img, t_mask, t_accf, t_accm, t_maxm, active)

            pl.store(accf, t_accf, [out_row, out_col])
            pl.store(accm, t_accm, [out_row, out_col])
            pl.store(maxm, t_maxm, [out_row, out_col])
