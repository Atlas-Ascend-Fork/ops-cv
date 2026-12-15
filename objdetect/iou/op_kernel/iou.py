# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# PyPTO DSL injects tiling-key constants (Aligned/Mode/io_dtype/...) at codegen
# time; the unused mask handles are kept for DSL lifetime management.
# ruff: noqa: F841, F821

import dataclasses
import inspect as _inspect
import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
from pypto_pro.runtime.opc import pypto_compile as _pto_compile
from pypto_pro.runtime.tilingkey import TilingKeyField

try:
    from pypto.pypto_impl import ir as _pypto_ir
    from pypto_pro.ir.op._op_registry import _OP_REGISTRY as _PYPRO_OP_REGISTRY
except ImportError:  # pragma: no cover - toolchains without the private registry
    _PYPRO_OP_REGISTRY = None

# pypto 0.2.1 has no parser entry for the scalar ``pl.astype()`` (added in 0.3.0).
# Register the same lowering the newer release uses (ir.cast) so one kernel source
# parses on both toolchains; newer releases already provide the entry.
if _PYPRO_OP_REGISTRY is not None and "astype" not in _PYPRO_OP_REGISTRY:

    def _parse_scalar_astype(self, call):
        span = self.span_tracker.get_span(call)
        return _pypto_ir.cast(
            self.parse_expression(call.args[0]),
            self.parse_expression(call.args[1]),
            span,
        )

    _PYPRO_OP_REGISTRY["astype"] = _parse_scalar_astype

P = pl.PipeType


class IouKey:
    Aligned = TilingKeyField(bits=1, values=[0, 1])
    Mode = TilingKeyField(bits=1, values=[0, 1])  # 0: IoU, 1: IoF


@dataclasses.dataclass
class IouTiling:
    N: int
    M: int
    group_rows: int
    groups_per_core: int
    k0: float
    k1: float
    eps: float
    delta: float


@pl.vector_function
def iou_vf_f16_a_iou(b, g, out, valid, eps, delta):
    for q in pl.range(0, pl.max(valid, 0), 64):
        live = pl.min(64, valid - q)
        wide_count = live * 2
        packed_count = live
        p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
        p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
        pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
        bx0_raw = vf.load_align(b, q, dist=pl.LoadDist.US_B16)
        add = 256 + q
        by0_raw = vf.load_align(b, add, dist=pl.LoadDist.US_B16)
        add_1 = 512 + q
        bx1_raw = vf.load_align(b, add_1, dist=pl.LoadDist.US_B16)
        add_2 = 768 + q
        by1_raw = vf.load_align(b, add_2, dist=pl.LoadDist.US_B16)
        gx0_raw = vf.load_align(g, q, dist=pl.LoadDist.US_B16)
        gy0_raw = vf.load_align(g, add, dist=pl.LoadDist.US_B16)
        gx1_raw = vf.load_align(g, add_1, dist=pl.LoadDist.US_B16)
        gy1_raw = vf.load_align(g, add_2, dist=pl.LoadDist.US_B16)
        bx0 = vf.astype(
            bx0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by0 = vf.astype(
            by0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        bx1 = vf.astype(
            bx1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by1 = vf.astype(
            by1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gx0 = vf.astype(
            gx0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gy0 = vf.astype(
            gy0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gx1 = vf.astype(
            gx1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gy1 = vf.astype(
            gy1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        bw0 = vf.sub(bx1, bx0, p32_1)
        bh0 = vf.sub(by1, by0, p32_1)
        gw0 = vf.sub(gx1, gx0, p32_1)
        gh0 = vf.sub(gy1, gy0, p32_1)
        bw = vf.adds(bw0, eps, p32_1)
        bh = vf.adds(bh0, eps, p32_1)
        gw = vf.adds(gw0, eps, p32_1)
        gh = vf.adds(gh0, eps, p32_1)
        ab = vf.mul(bw, bh, p32_1)
        ag = vf.mul(gw, gh, p32_1)
        right = vf.min(bx1, gx1, p32_1)
        left = vf.max(bx0, gx0, p32_1)
        top = vf.min(by1, gy1, p32_1)
        bottom = vf.max(by0, gy0, p32_1)
        iw0 = vf.sub(right, left, p32_1)
        ih0 = vf.sub(top, bottom, p32_1)
        iw1 = vf.adds(iw0, delta, p32_1)
        ih1 = vf.adds(ih0, delta, p32_1)
        iw = vf.maxs(iw1, 0.0, p32_1)
        ih = vf.maxs(ih1, 0.0, p32_1)
        inter = vf.mul(iw, ih, p32_1)
        part = vf.add(ab, ag, p32_1)
        denominator = vf.sub(part, inter, p32_1)
        value = vf.div(inter, denominator, p32_1)
        narrow = vf.astype(value, p32_1, dtype=pl.DT_FP16, saturate=pl.SaturateMode.OFF)
        dense, unused = vf.de_interleave(narrow, narrow)
        vf.store_align(
            out + q,
            dense,
            p16_1,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=1,
        )


@pl.vector_function
def iou_vf_f16_a_iof(b, g, out, valid, eps, delta):
    for q in pl.range(0, pl.max(valid, 0), 64):
        live = pl.min(64, valid - q)
        wide_count = live * 2
        packed_count = live
        p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
        p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
        pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
        bx0_raw = vf.load_align(b, q, dist=pl.LoadDist.US_B16)
        add = 256 + q
        by0_raw = vf.load_align(b, add, dist=pl.LoadDist.US_B16)
        add_1 = 512 + q
        bx1_raw = vf.load_align(b, add_1, dist=pl.LoadDist.US_B16)
        add_2 = 768 + q
        by1_raw = vf.load_align(b, add_2, dist=pl.LoadDist.US_B16)
        gx0_raw = vf.load_align(g, q, dist=pl.LoadDist.US_B16)
        gy0_raw = vf.load_align(g, add, dist=pl.LoadDist.US_B16)
        gx1_raw = vf.load_align(g, add_1, dist=pl.LoadDist.US_B16)
        gy1_raw = vf.load_align(g, add_2, dist=pl.LoadDist.US_B16)
        bx0 = vf.astype(
            bx0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by0 = vf.astype(
            by0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        bx1 = vf.astype(
            bx1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by1 = vf.astype(
            by1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gx0 = vf.astype(
            gx0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gy0 = vf.astype(
            gy0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gx1 = vf.astype(
            gx1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gy1 = vf.astype(
            gy1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gw0 = vf.sub(gx1, gx0, p32_1)
        gh0 = vf.sub(gy1, gy0, p32_1)
        gw = vf.adds(gw0, eps, p32_1)
        gh = vf.adds(gh0, eps, p32_1)
        ag = vf.mul(gw, gh, p32_1)
        right = vf.min(bx1, gx1, p32_1)
        left = vf.max(bx0, gx0, p32_1)
        top = vf.min(by1, gy1, p32_1)
        bottom = vf.max(by0, gy0, p32_1)
        iw0 = vf.sub(right, left, p32_1)
        ih0 = vf.sub(top, bottom, p32_1)
        iw1 = vf.adds(iw0, delta, p32_1)
        ih1 = vf.adds(ih0, delta, p32_1)
        iw = vf.maxs(iw1, 0.0, p32_1)
        ih = vf.maxs(ih1, 0.0, p32_1)
        inter = vf.mul(iw, ih, p32_1)
        value = vf.div(inter, ag, p32_1)
        narrow = vf.astype(value, p32_1, dtype=pl.DT_FP16, saturate=pl.SaturateMode.OFF)
        dense, unused = vf.de_interleave(narrow, narrow)
        vf.store_align(
            out + q,
            dense,
            p16_1,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=1,
        )


@pl.vector_function
def iou_vf_f16_c_iou(b, g, out, valid, eps, delta):
    _pall_u32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    _pall_f16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    for q in pl.range(0, pl.max(valid, 0), 64):
        live = pl.min(64, valid - q)
        wide_count = live * 2
        packed_count = live
        p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
        p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
        pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
        indices = vf.arange(0, dtype=pl.DT_UINT32)
        rows = vf.adds(indices, q, _pall_u32)
        last = vf.full(valid - 1, dtype=pl.DT_UINT32)
        safe = vf.min(rows, last, _pall_u32)
        offsets = vf.muls(safe, pl.const(16, pl.DT_UINT32), _pall_u32)
        iy0 = vf.adds(offsets, 1, _pall_u32)
        ix1 = vf.adds(offsets, 2, _pall_u32)
        iy1 = vf.adds(offsets, 3, _pall_u32)
        bx0_raw = vf.gather(b, offsets, _pall_f16)
        by0_raw = vf.gather(b, iy0, _pall_f16)
        bx1_raw = vf.gather(b, ix1, _pall_f16)
        by1_raw = vf.gather(b, iy1, _pall_f16)
        gx0_raw = vf.load_align(g, 0, dist=pl.LoadDist.BRC_B16)
        gy0_raw = vf.load_align(g, 1, dist=pl.LoadDist.BRC_B16)
        gx1_raw = vf.load_align(g, 2, dist=pl.LoadDist.BRC_B16)
        gy1_raw = vf.load_align(g, 3, dist=pl.LoadDist.BRC_B16)
        bx0 = vf.astype(
            bx0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by0 = vf.astype(
            by0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        bx1 = vf.astype(
            bx1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by1 = vf.astype(
            by1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gx0 = vf.astype(
            gx0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gy0 = vf.astype(
            gy0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gx1 = vf.astype(
            gx1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gy1 = vf.astype(
            gy1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        bw0 = vf.sub(bx1, bx0, p32_1)
        bh0 = vf.sub(by1, by0, p32_1)
        gw0 = vf.sub(gx1, gx0, p32_1)
        gh0 = vf.sub(gy1, gy0, p32_1)
        bw = vf.adds(bw0, eps, p32_1)
        bh = vf.adds(bh0, eps, p32_1)
        gw = vf.adds(gw0, eps, p32_1)
        gh = vf.adds(gh0, eps, p32_1)
        ab = vf.mul(bw, bh, p32_1)
        ag = vf.mul(gw, gh, p32_1)
        right = vf.min(bx1, gx1, p32_1)
        left = vf.max(bx0, gx0, p32_1)
        top = vf.min(by1, gy1, p32_1)
        bottom = vf.max(by0, gy0, p32_1)
        iw0 = vf.sub(right, left, p32_1)
        ih0 = vf.sub(top, bottom, p32_1)
        iw1 = vf.adds(iw0, delta, p32_1)
        ih1 = vf.adds(ih0, delta, p32_1)
        iw = vf.maxs(iw1, 0.0, p32_1)
        ih = vf.maxs(ih1, 0.0, p32_1)
        inter = vf.mul(iw, ih, p32_1)
        part = vf.sub(ab, inter, p32_1)
        denominator = vf.add(part, ag, p32_1)
        value = vf.div(inter, denominator, p32_1)
        narrow = vf.astype(value, p32_1, dtype=pl.DT_FP16, saturate=pl.SaturateMode.OFF)
        dense, unused = vf.de_interleave(narrow, narrow)
        vf.store_align(
            out + q,
            dense,
            p16_1,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=1,
        )


@pl.vector_function
def iou_batch_vf_f16_c_iou(b, g, out, valid, batch_rows, eps, delta):
    _pall_u32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    _pall_f16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    for q in pl.range(0, pl.max(valid, 0), 64):
        initial_bbox_live = pl.min(64, valid - q)
        bbox_live = initial_bbox_live
        bbox_wide_count = initial_bbox_live * 2
        bbox_p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        bbox_pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        bbox_p32_1 = vf.update_mask(bbox_live, dtype=pl.DT_FP32)
        bbox_pwide_1 = vf.update_mask(bbox_wide_count, dtype=pl.DT_FP16)
        indices = vf.arange(0, dtype=pl.DT_UINT32)
        rows = vf.adds(indices, q, _pall_u32)
        last = vf.full(valid - 1, dtype=pl.DT_UINT32)
        safe = vf.min(rows, last, _pall_u32)
        offsets = vf.muls(safe, pl.const(16, pl.DT_UINT32), _pall_u32)
        iy0 = vf.adds(offsets, 1, _pall_u32)
        ix1 = vf.adds(offsets, 2, _pall_u32)
        iy1 = vf.adds(offsets, 3, _pall_u32)
        bx0_raw = vf.gather(b, offsets, _pall_f16)
        by0_raw = vf.gather(b, iy0, _pall_f16)
        bx1_raw = vf.gather(b, ix1, _pall_f16)
        by1_raw = vf.gather(b, iy1, _pall_f16)
        bx0 = vf.astype(
            bx0_raw, bbox_pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by0 = vf.astype(
            by0_raw, bbox_pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        bx1 = vf.astype(
            bx1_raw, bbox_pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by1 = vf.astype(
            by1_raw, bbox_pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        bw0 = vf.sub(bx1, bx0, bbox_p32_1)
        bh0 = vf.sub(by1, by0, bbox_p32_1)
        bw = vf.adds(bw0, eps, bbox_p32_1)
        bh = vf.adds(bh0, eps, bbox_p32_1)
        ab = vf.mul(bw, bh, bbox_p32_1)
        for gt_row in pl.range(0, pl.max(batch_rows, 0), 1):
            initial_live = pl.min(64, valid - q)
            live = initial_live
            wide_count = initial_live * 2
            packed_count = live
            p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
            pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
            p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
            p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
            pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
            mul_2 = gt_row * 16
            gx0_raw = vf.load_align(g, mul_2, dist=pl.LoadDist.BRC_B16)
            gy0_raw = vf.load_align(g, mul_2 + 1, dist=pl.LoadDist.BRC_B16)
            gx1_raw = vf.load_align(g, mul_2 + 2, dist=pl.LoadDist.BRC_B16)
            gy1_raw = vf.load_align(g, mul_2 + 3, dist=pl.LoadDist.BRC_B16)
            gx0 = vf.astype(
                gx0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
            )
            gy0 = vf.astype(
                gy0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
            )
            gx1 = vf.astype(
                gx1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
            )
            gy1 = vf.astype(
                gy1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
            )
            gw0 = vf.sub(gx1, gx0, p32_1)
            gh0 = vf.sub(gy1, gy0, p32_1)
            gw = vf.adds(gw0, eps, p32_1)
            gh = vf.adds(gh0, eps, p32_1)
            ag = vf.mul(gw, gh, p32_1)
            right = vf.min(bx1, gx1, p32_1)
            left = vf.max(bx0, gx0, p32_1)
            top = vf.min(by1, gy1, p32_1)
            bottom = vf.max(by0, gy0, p32_1)
            iw0 = vf.sub(right, left, p32_1)
            ih0 = vf.sub(top, bottom, p32_1)
            iw1 = vf.adds(iw0, delta, p32_1)
            ih1 = vf.adds(ih0, delta, p32_1)
            iw = vf.maxs(iw1, 0.0, p32_1)
            ih = vf.maxs(ih1, 0.0, p32_1)
            inter = vf.mul(iw, ih, p32_1)
            part = vf.sub(ab, inter, p32_1)
            denominator = vf.add(part, ag, p32_1)
            value = vf.div(inter, denominator, p32_1)
            narrow = vf.astype(
                value, p32_1, dtype=pl.DT_FP16, saturate=pl.SaturateMode.OFF
            )
            dense, unused = vf.de_interleave(narrow, narrow)
            vf.store_align(
                out + (gt_row * 64 + q),
                dense,
                p16_1,
                data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=1,
            )


@pl.vector_function
def iou_vf_f16_c_iof(b, g, out, valid, eps, delta):
    _pall_u32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    _pall_f16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    for q in pl.range(0, pl.max(valid, 0), 64):
        live = pl.min(64, valid - q)
        wide_count = live * 2
        packed_count = live
        p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
        p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
        pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
        indices = vf.arange(0, dtype=pl.DT_UINT32)
        rows = vf.adds(indices, q, _pall_u32)
        last = vf.full(valid - 1, dtype=pl.DT_UINT32)
        safe = vf.min(rows, last, _pall_u32)
        offsets = vf.muls(safe, pl.const(16, pl.DT_UINT32), _pall_u32)
        iy0 = vf.adds(offsets, 1, _pall_u32)
        ix1 = vf.adds(offsets, 2, _pall_u32)
        iy1 = vf.adds(offsets, 3, _pall_u32)
        bx0_raw = vf.gather(b, offsets, _pall_f16)
        by0_raw = vf.gather(b, iy0, _pall_f16)
        bx1_raw = vf.gather(b, ix1, _pall_f16)
        by1_raw = vf.gather(b, iy1, _pall_f16)
        gx0_raw = vf.load_align(g, 0, dist=pl.LoadDist.BRC_B16)
        gy0_raw = vf.load_align(g, 1, dist=pl.LoadDist.BRC_B16)
        gx1_raw = vf.load_align(g, 2, dist=pl.LoadDist.BRC_B16)
        gy1_raw = vf.load_align(g, 3, dist=pl.LoadDist.BRC_B16)
        bx0 = vf.astype(
            bx0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by0 = vf.astype(
            by0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        bx1 = vf.astype(
            bx1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by1 = vf.astype(
            by1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gx0 = vf.astype(
            gx0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gy0 = vf.astype(
            gy0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gx1 = vf.astype(
            gx1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gy1 = vf.astype(
            gy1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        gw0 = vf.sub(gx1, gx0, p32_1)
        gh0 = vf.sub(gy1, gy0, p32_1)
        gw = vf.adds(gw0, eps, p32_1)
        gh = vf.adds(gh0, eps, p32_1)
        ag = vf.mul(gw, gh, p32_1)
        right = vf.min(bx1, gx1, p32_1)
        left = vf.max(bx0, gx0, p32_1)
        top = vf.min(by1, gy1, p32_1)
        bottom = vf.max(by0, gy0, p32_1)
        iw0 = vf.sub(right, left, p32_1)
        ih0 = vf.sub(top, bottom, p32_1)
        iw1 = vf.adds(iw0, delta, p32_1)
        ih1 = vf.adds(ih0, delta, p32_1)
        iw = vf.maxs(iw1, 0.0, p32_1)
        ih = vf.maxs(ih1, 0.0, p32_1)
        inter = vf.mul(iw, ih, p32_1)
        value = vf.div(inter, ag, p32_1)
        narrow = vf.astype(value, p32_1, dtype=pl.DT_FP16, saturate=pl.SaturateMode.OFF)
        dense, unused = vf.de_interleave(narrow, narrow)
        vf.store_align(
            out + q,
            dense,
            p16_1,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=1,
        )


@pl.vector_function
def iou_batch_vf_f16_c_iof(b, g, out, valid, batch_rows, eps, delta):
    _pall_u32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    _pall_f16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    for q in pl.range(0, pl.max(valid, 0), 64):
        initial_bbox_live = pl.min(64, valid - q)
        bbox_live = initial_bbox_live
        bbox_wide_count = initial_bbox_live * 2
        bbox_p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        bbox_pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        bbox_p32_1 = vf.update_mask(bbox_live, dtype=pl.DT_FP32)
        bbox_pwide_1 = vf.update_mask(bbox_wide_count, dtype=pl.DT_FP16)
        indices = vf.arange(0, dtype=pl.DT_UINT32)
        rows = vf.adds(indices, q, _pall_u32)
        last = vf.full(valid - 1, dtype=pl.DT_UINT32)
        safe = vf.min(rows, last, _pall_u32)
        offsets = vf.muls(safe, pl.const(16, pl.DT_UINT32), _pall_u32)
        iy0 = vf.adds(offsets, 1, _pall_u32)
        ix1 = vf.adds(offsets, 2, _pall_u32)
        iy1 = vf.adds(offsets, 3, _pall_u32)
        bx0_raw = vf.gather(b, offsets, _pall_f16)
        by0_raw = vf.gather(b, iy0, _pall_f16)
        bx1_raw = vf.gather(b, ix1, _pall_f16)
        by1_raw = vf.gather(b, iy1, _pall_f16)
        bx0 = vf.astype(
            bx0_raw, bbox_pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by0 = vf.astype(
            by0_raw, bbox_pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        bx1 = vf.astype(
            bx1_raw, bbox_pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        by1 = vf.astype(
            by1_raw, bbox_pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        for gt_row in pl.range(0, pl.max(batch_rows, 0), 1):
            initial_live = pl.min(64, valid - q)
            live = initial_live
            wide_count = initial_live * 2
            packed_count = live
            p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
            pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
            p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
            p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
            pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
            mul_2 = gt_row * 16
            gx0_raw = vf.load_align(g, mul_2, dist=pl.LoadDist.BRC_B16)
            gy0_raw = vf.load_align(g, mul_2 + 1, dist=pl.LoadDist.BRC_B16)
            gx1_raw = vf.load_align(g, mul_2 + 2, dist=pl.LoadDist.BRC_B16)
            gy1_raw = vf.load_align(g, mul_2 + 3, dist=pl.LoadDist.BRC_B16)
            gx0 = vf.astype(
                gx0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
            )
            gy0 = vf.astype(
                gy0_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
            )
            gx1 = vf.astype(
                gx1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
            )
            gy1 = vf.astype(
                gy1_raw, pwide_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
            )
            gw0 = vf.sub(gx1, gx0, p32_1)
            gh0 = vf.sub(gy1, gy0, p32_1)
            gw = vf.adds(gw0, eps, p32_1)
            gh = vf.adds(gh0, eps, p32_1)
            ag = vf.mul(gw, gh, p32_1)
            right = vf.min(bx1, gx1, p32_1)
            left = vf.max(bx0, gx0, p32_1)
            top = vf.min(by1, gy1, p32_1)
            bottom = vf.max(by0, gy0, p32_1)
            iw0 = vf.sub(right, left, p32_1)
            ih0 = vf.sub(top, bottom, p32_1)
            iw1 = vf.adds(iw0, delta, p32_1)
            ih1 = vf.adds(ih0, delta, p32_1)
            iw = vf.maxs(iw1, 0.0, p32_1)
            ih = vf.maxs(ih1, 0.0, p32_1)
            inter = vf.mul(iw, ih, p32_1)
            value = vf.div(inter, ag, p32_1)
            narrow = vf.astype(
                value, p32_1, dtype=pl.DT_FP16, saturate=pl.SaturateMode.OFF
            )
            dense, unused = vf.de_interleave(narrow, narrow)
            vf.store_align(
                out + (gt_row * 64 + q),
                dense,
                p16_1,
                data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=1,
            )


@pl.vector_function
def iou_vf_f32_a_iou(b, g, out, valid, _ascr_k0, _ascr_k1, eps, delta):
    _pall_u8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    for q in pl.range(0, pl.max(valid, 0), 64):
        live = pl.min(64, valid - q)
        wide_count = live * 2
        packed_count = live
        p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
        p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
        pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
        bx0_raw = vf.load_align(b, q)
        add = 256 + q
        by0_raw = vf.load_align(b, add)
        add_1 = 512 + q
        bx1_raw = vf.load_align(b, add_1)
        add_2 = 768 + q
        by1_raw = vf.load_align(b, add_2)
        gx0_raw = vf.load_align(g, q)
        gy0_raw = vf.load_align(g, add)
        gx1_raw = vf.load_align(g, add_1)
        gy1_raw = vf.load_align(g, add_2)
        bw0 = vf.sub(bx1_raw, bx0_raw, p32_1)
        bh0 = vf.sub(by1_raw, by0_raw, p32_1)
        gw0 = vf.sub(gx1_raw, gx0_raw, p32_1)
        gh0 = vf.sub(gy1_raw, gy0_raw, p32_1)
        bw = vf.adds(bw0, eps, p32_1)
        bh = vf.adds(bh0, eps, p32_1)
        gw = vf.adds(gw0, eps, p32_1)
        gh = vf.adds(gh0, eps, p32_1)
        ab = vf.mul(bw, bh, p32_1)
        ag = vf.mul(gw, gh, p32_1)
        right = vf.min(bx1_raw, gx1_raw, p32_1)
        left = vf.max(bx0_raw, gx0_raw, p32_1)
        top = vf.min(by1_raw, gy1_raw, p32_1)
        bottom = vf.max(by0_raw, gy0_raw, p32_1)
        iw0 = vf.sub(right, left, p32_1)
        ih0 = vf.sub(top, bottom, p32_1)
        iw1 = vf.adds(iw0, delta, p32_1)
        ih1 = vf.adds(ih0, delta, p32_1)
        iw = vf.maxs(iw1, 0.0, p32_1)
        ih = vf.maxs(ih1, 0.0, p32_1)
        inter = vf.mul(iw, ih, p32_1)
        part = vf.add(ab, ag, p32_1)
        denominator = vf.sub(part, inter, p32_1)
        threshold = vf.full(1.0, dtype=pl.DT_FP32)
        tiny = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        tiny = vf.lt(denominator, threshold, p32_1)
        scaled_numerator = vf.muls(inter, 1.8446744073709552e19, tiny)
        scaled_denominator = vf.muls(denominator, 1.8446744073709552e19, tiny)
        numerator_for_div = vf.select(scaled_numerator, inter, tiny)
        denominator_for_div = vf.select(scaled_denominator, denominator, tiny)
        direct_quotient = vf.div(numerator_for_div, denominator_for_div, p32_1)
        zero = vf.full(0.0, dtype=pl.DT_FP32)
        small_limit = vf.full(16.0, dtype=pl.DT_FP32)
        zero_quotient = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        positive_numerator = vf.create_mask(
            pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
        )
        bounded_numerator = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        recover_input = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        recover = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        zero_quotient = vf.eq(direct_quotient, zero, p32_1)
        positive_numerator = vf.gt(numerator_for_div, zero, p32_1)
        bounded_numerator = vf.lt(numerator_for_div, small_limit, p32_1)
        recover_input_1 = vf.and_(
            positive_numerator, bounded_numerator, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        recover_1 = vf.and_(
            recover_input_1, zero_quotient, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        positive_residual = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        exact_midpoint = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        odd = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        tie_up = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        unit_numerator = vf.muls(numerator_for_div, 1.8446744073709552e19, recover_1)
        unit_denominator = vf.muls(denominator_for_div, _ascr_k0, recover_1)
        unit_quotient = vf.div(unit_numerator, unit_denominator, recover_1)
        cast_limit = vf.full(1073741824.0, dtype=pl.DT_FP32)
        nonnegative_quotient = vf.create_mask(
            pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
        )
        below_cast_limit = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        finite_range = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        cast_guard = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        nonnegative_quotient = vf.ge(unit_quotient, zero, recover_1)
        below_cast_limit = vf.lt(unit_quotient, cast_limit, recover_1)
        finite_range_1 = vf.and_(
            nonnegative_quotient, below_cast_limit, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        cast_guard_1 = vf.and_(
            recover_1, finite_range_1, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        lower = vf.astype(
            unit_quotient,
            cast_guard_1,
            dtype=pl.DT_INT32,
            round_mode=pl.VFRoundMode.CAST_FLOOR,
            saturate=pl.SaturateMode.OFF,
        )
        lower_float = vf.astype(
            lower, cast_guard_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        midpoint = vf.adds(lower_float, 0.5, cast_guard_1)
        negative_denominator = vf.muls(unit_denominator, -1.0, cast_guard_1)
        residual = vf.adds(unit_numerator, 0.0, cast_guard_1)
        residual = vf.mul_add_dst(negative_denominator, midpoint, cast_guard_1)
        positive_residual = vf.gt(residual, zero, cast_guard_1)
        exact_midpoint = vf.eq(residual, zero, cast_guard_1)
        one_int = vf.full(1, dtype=pl.DT_INT32)
        parity = vf.and_(lower, one_int, cast_guard_1)
        odd = vf.eq(parity, one_int, cast_guard_1)
        tie_up_1 = vf.and_(exact_midpoint, odd, _pall_u8, mode=pl.MergeMode.ZEROING)
        upper_float = vf.adds(lower_float, 1.0, cast_guard_1)
        residual_choice = vf.select(upper_float, lower_float, positive_residual)
        rounded_units = vf.select(upper_float, residual_choice, tie_up_1)
        restored_quotient = vf.muls(rounded_units, _ascr_k1, cast_guard_1)
        value = vf.select(restored_quotient, direct_quotient, cast_guard_1)
        vf.store_align(
            out + q,
            value,
            p32_1,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=1,
        )


@pl.vector_function
def iou_vf_f32_a_iof(b, g, out, valid, _ascr_k0, _ascr_k1, eps, delta):
    _pall_u8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    for q in pl.range(0, pl.max(valid, 0), 64):
        live = pl.min(64, valid - q)
        wide_count = live * 2
        packed_count = live
        p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
        p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
        pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
        bx0_raw = vf.load_align(b, q)
        add = 256 + q
        by0_raw = vf.load_align(b, add)
        add_1 = 512 + q
        bx1_raw = vf.load_align(b, add_1)
        add_2 = 768 + q
        by1_raw = vf.load_align(b, add_2)
        gx0_raw = vf.load_align(g, q)
        gy0_raw = vf.load_align(g, add)
        gx1_raw = vf.load_align(g, add_1)
        gy1_raw = vf.load_align(g, add_2)
        gw0 = vf.sub(gx1_raw, gx0_raw, p32_1)
        gh0 = vf.sub(gy1_raw, gy0_raw, p32_1)
        gw = vf.adds(gw0, eps, p32_1)
        gh = vf.adds(gh0, eps, p32_1)
        ag = vf.mul(gw, gh, p32_1)
        right = vf.min(bx1_raw, gx1_raw, p32_1)
        left = vf.max(bx0_raw, gx0_raw, p32_1)
        top = vf.min(by1_raw, gy1_raw, p32_1)
        bottom = vf.max(by0_raw, gy0_raw, p32_1)
        iw0 = vf.sub(right, left, p32_1)
        ih0 = vf.sub(top, bottom, p32_1)
        iw1 = vf.adds(iw0, delta, p32_1)
        ih1 = vf.adds(ih0, delta, p32_1)
        iw = vf.maxs(iw1, 0.0, p32_1)
        ih = vf.maxs(ih1, 0.0, p32_1)
        inter = vf.mul(iw, ih, p32_1)
        threshold = vf.full(1.0, dtype=pl.DT_FP32)
        tiny = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        tiny = vf.lt(ag, threshold, p32_1)
        scaled_numerator = vf.muls(inter, 1.8446744073709552e19, tiny)
        scaled_denominator = vf.muls(ag, 1.8446744073709552e19, tiny)
        numerator_for_div = vf.select(scaled_numerator, inter, tiny)
        denominator_for_div = vf.select(scaled_denominator, ag, tiny)
        direct_quotient = vf.div(numerator_for_div, denominator_for_div, p32_1)
        zero = vf.full(0.0, dtype=pl.DT_FP32)
        small_limit = vf.full(16.0, dtype=pl.DT_FP32)
        zero_quotient = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        positive_numerator = vf.create_mask(
            pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
        )
        bounded_numerator = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        recover_input = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        recover = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        zero_quotient = vf.eq(direct_quotient, zero, p32_1)
        positive_numerator = vf.gt(numerator_for_div, zero, p32_1)
        bounded_numerator = vf.lt(numerator_for_div, small_limit, p32_1)
        recover_input_1 = vf.and_(
            positive_numerator, bounded_numerator, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        recover_1 = vf.and_(
            recover_input_1, zero_quotient, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        positive_residual = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        exact_midpoint = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        odd = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        tie_up = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        unit_numerator = vf.muls(numerator_for_div, 1.8446744073709552e19, recover_1)
        unit_denominator = vf.muls(denominator_for_div, _ascr_k0, recover_1)
        unit_quotient = vf.div(unit_numerator, unit_denominator, recover_1)
        cast_limit = vf.full(1073741824.0, dtype=pl.DT_FP32)
        nonnegative_quotient = vf.create_mask(
            pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
        )
        below_cast_limit = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        finite_range = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        cast_guard = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        nonnegative_quotient = vf.ge(unit_quotient, zero, recover_1)
        below_cast_limit = vf.lt(unit_quotient, cast_limit, recover_1)
        finite_range_1 = vf.and_(
            nonnegative_quotient, below_cast_limit, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        cast_guard_1 = vf.and_(
            recover_1, finite_range_1, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        lower = vf.astype(
            unit_quotient,
            cast_guard_1,
            dtype=pl.DT_INT32,
            round_mode=pl.VFRoundMode.CAST_FLOOR,
            saturate=pl.SaturateMode.OFF,
        )
        lower_float = vf.astype(
            lower, cast_guard_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        midpoint = vf.adds(lower_float, 0.5, cast_guard_1)
        negative_denominator = vf.muls(unit_denominator, -1.0, cast_guard_1)
        residual = vf.adds(unit_numerator, 0.0, cast_guard_1)
        residual = vf.mul_add_dst(negative_denominator, midpoint, cast_guard_1)
        positive_residual = vf.gt(residual, zero, cast_guard_1)
        exact_midpoint = vf.eq(residual, zero, cast_guard_1)
        one_int = vf.full(1, dtype=pl.DT_INT32)
        parity = vf.and_(lower, one_int, cast_guard_1)
        odd = vf.eq(parity, one_int, cast_guard_1)
        tie_up_1 = vf.and_(exact_midpoint, odd, _pall_u8, mode=pl.MergeMode.ZEROING)
        upper_float = vf.adds(lower_float, 1.0, cast_guard_1)
        residual_choice = vf.select(upper_float, lower_float, positive_residual)
        rounded_units = vf.select(upper_float, residual_choice, tie_up_1)
        restored_quotient = vf.muls(rounded_units, _ascr_k1, cast_guard_1)
        value = vf.select(restored_quotient, direct_quotient, cast_guard_1)
        vf.store_align(
            out + q,
            value,
            p32_1,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=1,
        )


@pl.vector_function
def iou_vf_f32_c_iou(b, g, out, valid, _ascr_k0, _ascr_k1, eps, delta):
    _pall_u32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    _pall_u8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    for q in pl.range(0, pl.max(valid, 0), 64):
        live = pl.min(64, valid - q)
        wide_count = live * 2
        packed_count = live
        p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
        p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
        pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
        indices = vf.arange(0, dtype=pl.DT_UINT32)
        rows = vf.adds(indices, q, _pall_u32)
        last = vf.full(valid - 1, dtype=pl.DT_UINT32)
        safe = vf.min(rows, last, _pall_u32)
        offsets = vf.muls(safe, pl.const(8, pl.DT_UINT32), _pall_u32)
        iy0 = vf.adds(offsets, 1, _pall_u32)
        ix1 = vf.adds(offsets, 2, _pall_u32)
        iy1 = vf.adds(offsets, 3, _pall_u32)
        bx0_raw = vf.gather(b, offsets, _pall_f32)
        by0_raw = vf.gather(b, iy0, _pall_f32)
        bx1_raw = vf.gather(b, ix1, _pall_f32)
        by1_raw = vf.gather(b, iy1, _pall_f32)
        gx0_raw = vf.load_align(g, 0, dist=pl.LoadDist.BRC_B32)
        gy0_raw = vf.load_align(g, 1, dist=pl.LoadDist.BRC_B32)
        gx1_raw = vf.load_align(g, 2, dist=pl.LoadDist.BRC_B32)
        gy1_raw = vf.load_align(g, 3, dist=pl.LoadDist.BRC_B32)
        bw0 = vf.sub(bx1_raw, bx0_raw, p32_1)
        bh0 = vf.sub(by1_raw, by0_raw, p32_1)
        gw0 = vf.sub(gx1_raw, gx0_raw, p32_1)
        gh0 = vf.sub(gy1_raw, gy0_raw, p32_1)
        bw = vf.adds(bw0, eps, p32_1)
        bh = vf.adds(bh0, eps, p32_1)
        gw = vf.adds(gw0, eps, p32_1)
        gh = vf.adds(gh0, eps, p32_1)
        ab = vf.mul(bw, bh, p32_1)
        ag = vf.mul(gw, gh, p32_1)
        right = vf.min(bx1_raw, gx1_raw, p32_1)
        left = vf.max(bx0_raw, gx0_raw, p32_1)
        top = vf.min(by1_raw, gy1_raw, p32_1)
        bottom = vf.max(by0_raw, gy0_raw, p32_1)
        iw0 = vf.sub(right, left, p32_1)
        ih0 = vf.sub(top, bottom, p32_1)
        iw1 = vf.adds(iw0, delta, p32_1)
        ih1 = vf.adds(ih0, delta, p32_1)
        iw = vf.maxs(iw1, 0.0, p32_1)
        ih = vf.maxs(ih1, 0.0, p32_1)
        inter = vf.mul(iw, ih, p32_1)
        part = vf.sub(ab, inter, p32_1)
        denominator = vf.add(part, ag, p32_1)
        threshold = vf.full(1.0, dtype=pl.DT_FP32)
        tiny = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        tiny = vf.lt(denominator, threshold, p32_1)
        scaled_numerator = vf.muls(inter, 1.8446744073709552e19, tiny)
        scaled_denominator = vf.muls(denominator, 1.8446744073709552e19, tiny)
        numerator_for_div = vf.select(scaled_numerator, inter, tiny)
        denominator_for_div = vf.select(scaled_denominator, denominator, tiny)
        direct_quotient = vf.div(numerator_for_div, denominator_for_div, p32_1)
        zero = vf.full(0.0, dtype=pl.DT_FP32)
        small_limit = vf.full(16.0, dtype=pl.DT_FP32)
        zero_quotient = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        positive_numerator = vf.create_mask(
            pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
        )
        bounded_numerator = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        recover_input = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        recover = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        zero_quotient = vf.eq(direct_quotient, zero, p32_1)
        positive_numerator = vf.gt(numerator_for_div, zero, p32_1)
        bounded_numerator = vf.lt(numerator_for_div, small_limit, p32_1)
        recover_input_1 = vf.and_(
            positive_numerator, bounded_numerator, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        recover_1 = vf.and_(
            recover_input_1, zero_quotient, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        positive_residual = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        exact_midpoint = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        odd = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        tie_up = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        unit_numerator = vf.muls(numerator_for_div, 1.8446744073709552e19, recover_1)
        unit_denominator = vf.muls(denominator_for_div, _ascr_k0, recover_1)
        unit_quotient = vf.div(unit_numerator, unit_denominator, recover_1)
        cast_limit = vf.full(1073741824.0, dtype=pl.DT_FP32)
        nonnegative_quotient = vf.create_mask(
            pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
        )
        below_cast_limit = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        finite_range = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        cast_guard = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        nonnegative_quotient = vf.ge(unit_quotient, zero, recover_1)
        below_cast_limit = vf.lt(unit_quotient, cast_limit, recover_1)
        finite_range_1 = vf.and_(
            nonnegative_quotient, below_cast_limit, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        cast_guard_1 = vf.and_(
            recover_1, finite_range_1, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        lower = vf.astype(
            unit_quotient,
            cast_guard_1,
            dtype=pl.DT_INT32,
            round_mode=pl.VFRoundMode.CAST_FLOOR,
            saturate=pl.SaturateMode.OFF,
        )
        lower_float = vf.astype(
            lower, cast_guard_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        midpoint = vf.adds(lower_float, 0.5, cast_guard_1)
        negative_denominator = vf.muls(unit_denominator, -1.0, cast_guard_1)
        residual = vf.adds(unit_numerator, 0.0, cast_guard_1)
        residual = vf.mul_add_dst(negative_denominator, midpoint, cast_guard_1)
        positive_residual = vf.gt(residual, zero, cast_guard_1)
        exact_midpoint = vf.eq(residual, zero, cast_guard_1)
        one_int = vf.full(1, dtype=pl.DT_INT32)
        parity = vf.and_(lower, one_int, cast_guard_1)
        odd = vf.eq(parity, one_int, cast_guard_1)
        tie_up_1 = vf.and_(exact_midpoint, odd, _pall_u8, mode=pl.MergeMode.ZEROING)
        upper_float = vf.adds(lower_float, 1.0, cast_guard_1)
        residual_choice = vf.select(upper_float, lower_float, positive_residual)
        rounded_units = vf.select(upper_float, residual_choice, tie_up_1)
        restored_quotient = vf.muls(rounded_units, _ascr_k1, cast_guard_1)
        value = vf.select(restored_quotient, direct_quotient, cast_guard_1)
        vf.store_align(
            out + q,
            value,
            p32_1,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=1,
        )


@pl.vector_function
def iou_batch_vf_f32_c_iou(
    b, g, out, valid, batch_rows, _ascr_k0, _ascr_k1, eps, delta
):
    _pall_u32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    _pall_u8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    for q in pl.range(0, pl.max(valid, 0), 64):
        initial_bbox_live = pl.min(64, valid - q)
        bbox_live = initial_bbox_live
        bbox_wide_count = initial_bbox_live * 2
        bbox_p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        bbox_pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        bbox_p32_1 = vf.update_mask(bbox_live, dtype=pl.DT_FP32)
        bbox_pwide_1 = vf.update_mask(bbox_wide_count, dtype=pl.DT_FP16)
        indices = vf.arange(0, dtype=pl.DT_UINT32)
        rows = vf.adds(indices, q, _pall_u32)
        last = vf.full(valid - 1, dtype=pl.DT_UINT32)
        safe = vf.min(rows, last, _pall_u32)
        offsets = vf.muls(safe, pl.const(8, pl.DT_UINT32), _pall_u32)
        iy0 = vf.adds(offsets, 1, _pall_u32)
        ix1 = vf.adds(offsets, 2, _pall_u32)
        iy1 = vf.adds(offsets, 3, _pall_u32)
        bx0_raw = vf.gather(b, offsets, _pall_f32)
        by0_raw = vf.gather(b, iy0, _pall_f32)
        bx1_raw = vf.gather(b, ix1, _pall_f32)
        by1_raw = vf.gather(b, iy1, _pall_f32)
        bw0 = vf.sub(bx1_raw, bx0_raw, bbox_p32_1)
        bh0 = vf.sub(by1_raw, by0_raw, bbox_p32_1)
        bw = vf.adds(bw0, eps, bbox_p32_1)
        bh = vf.adds(bh0, eps, bbox_p32_1)
        ab = vf.mul(bw, bh, bbox_p32_1)
        for gt_row in pl.range(0, pl.max(batch_rows, 0), 1):
            initial_live = pl.min(64, valid - q)
            live = initial_live
            wide_count = initial_live * 2
            packed_count = live
            p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
            pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
            p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
            p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
            pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
            mul_2 = gt_row * 8
            gx0_raw = vf.load_align(g, mul_2, dist=pl.LoadDist.BRC_B32)
            gy0_raw = vf.load_align(g, mul_2 + 1, dist=pl.LoadDist.BRC_B32)
            gx1_raw = vf.load_align(g, mul_2 + 2, dist=pl.LoadDist.BRC_B32)
            gy1_raw = vf.load_align(g, mul_2 + 3, dist=pl.LoadDist.BRC_B32)
            gw0 = vf.sub(gx1_raw, gx0_raw, p32_1)
            gh0 = vf.sub(gy1_raw, gy0_raw, p32_1)
            gw = vf.adds(gw0, eps, p32_1)
            gh = vf.adds(gh0, eps, p32_1)
            ag = vf.mul(gw, gh, p32_1)
            right = vf.min(bx1_raw, gx1_raw, p32_1)
            left = vf.max(bx0_raw, gx0_raw, p32_1)
            top = vf.min(by1_raw, gy1_raw, p32_1)
            bottom = vf.max(by0_raw, gy0_raw, p32_1)
            iw0 = vf.sub(right, left, p32_1)
            ih0 = vf.sub(top, bottom, p32_1)
            iw1 = vf.adds(iw0, delta, p32_1)
            ih1 = vf.adds(ih0, delta, p32_1)
            iw = vf.maxs(iw1, 0.0, p32_1)
            ih = vf.maxs(ih1, 0.0, p32_1)
            inter = vf.mul(iw, ih, p32_1)
            part = vf.sub(ab, inter, p32_1)
            denominator = vf.add(part, ag, p32_1)
            threshold = vf.full(1.0, dtype=pl.DT_FP32)
            tiny = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            tiny = vf.lt(denominator, threshold, p32_1)
            scaled_numerator = vf.muls(inter, 1.8446744073709552e19, tiny)
            scaled_denominator = vf.muls(denominator, 1.8446744073709552e19, tiny)
            numerator_for_div = vf.select(scaled_numerator, inter, tiny)
            denominator_for_div = vf.select(scaled_denominator, denominator, tiny)
            direct_quotient = vf.div(numerator_for_div, denominator_for_div, p32_1)
            zero = vf.full(0.0, dtype=pl.DT_FP32)
            small_limit = vf.full(16.0, dtype=pl.DT_FP32)
            zero_quotient = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            positive_numerator = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            bounded_numerator = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            recover_input = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            recover = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            zero_quotient = vf.eq(direct_quotient, zero, p32_1)
            positive_numerator = vf.gt(numerator_for_div, zero, p32_1)
            bounded_numerator = vf.lt(numerator_for_div, small_limit, p32_1)
            recover_input_1 = vf.and_(
                positive_numerator,
                bounded_numerator,
                _pall_u8,
                mode=pl.MergeMode.ZEROING,
            )
            recover_1 = vf.and_(
                recover_input_1, zero_quotient, _pall_u8, mode=pl.MergeMode.ZEROING
            )
            positive_residual = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            exact_midpoint = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            odd = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            tie_up = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            unit_numerator = vf.muls(
                numerator_for_div, 1.8446744073709552e19, recover_1
            )
            unit_denominator = vf.muls(denominator_for_div, _ascr_k0, recover_1)
            unit_quotient = vf.div(unit_numerator, unit_denominator, recover_1)
            cast_limit = vf.full(1073741824.0, dtype=pl.DT_FP32)
            nonnegative_quotient = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            below_cast_limit = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            finite_range = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            cast_guard = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            nonnegative_quotient = vf.ge(unit_quotient, zero, recover_1)
            below_cast_limit = vf.lt(unit_quotient, cast_limit, recover_1)
            finite_range_1 = vf.and_(
                nonnegative_quotient,
                below_cast_limit,
                _pall_u8,
                mode=pl.MergeMode.ZEROING,
            )
            cast_guard_1 = vf.and_(
                recover_1, finite_range_1, _pall_u8, mode=pl.MergeMode.ZEROING
            )
            lower = vf.astype(
                unit_quotient,
                cast_guard_1,
                dtype=pl.DT_INT32,
                round_mode=pl.VFRoundMode.CAST_FLOOR,
                saturate=pl.SaturateMode.OFF,
            )
            lower_float = vf.astype(
                lower, cast_guard_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
            )
            midpoint = vf.adds(lower_float, 0.5, cast_guard_1)
            negative_denominator = vf.muls(unit_denominator, -1.0, cast_guard_1)
            residual = vf.adds(unit_numerator, 0.0, cast_guard_1)
            residual = vf.mul_add_dst(negative_denominator, midpoint, cast_guard_1)
            positive_residual = vf.gt(residual, zero, cast_guard_1)
            exact_midpoint = vf.eq(residual, zero, cast_guard_1)
            one_int = vf.full(1, dtype=pl.DT_INT32)
            parity = vf.and_(lower, one_int, cast_guard_1)
            odd = vf.eq(parity, one_int, cast_guard_1)
            tie_up_1 = vf.and_(exact_midpoint, odd, _pall_u8, mode=pl.MergeMode.ZEROING)
            upper_float = vf.adds(lower_float, 1.0, cast_guard_1)
            residual_choice = vf.select(upper_float, lower_float, positive_residual)
            rounded_units = vf.select(upper_float, residual_choice, tie_up_1)
            restored_quotient = vf.muls(rounded_units, _ascr_k1, cast_guard_1)
            value = vf.select(restored_quotient, direct_quotient, cast_guard_1)
            vf.store_align(
                out + (gt_row * 64 + q),
                value,
                p32_1,
                data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=1,
            )


@pl.vector_function
def iou_vf_f32_c_iof(b, g, out, valid, _ascr_k0, _ascr_k1, eps, delta):
    _pall_u32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    _pall_u8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    for q in pl.range(0, pl.max(valid, 0), 64):
        live = pl.min(64, valid - q)
        wide_count = live * 2
        packed_count = live
        p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
        p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
        pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
        indices = vf.arange(0, dtype=pl.DT_UINT32)
        rows = vf.adds(indices, q, _pall_u32)
        last = vf.full(valid - 1, dtype=pl.DT_UINT32)
        safe = vf.min(rows, last, _pall_u32)
        offsets = vf.muls(safe, pl.const(8, pl.DT_UINT32), _pall_u32)
        iy0 = vf.adds(offsets, 1, _pall_u32)
        ix1 = vf.adds(offsets, 2, _pall_u32)
        iy1 = vf.adds(offsets, 3, _pall_u32)
        bx0_raw = vf.gather(b, offsets, _pall_f32)
        by0_raw = vf.gather(b, iy0, _pall_f32)
        bx1_raw = vf.gather(b, ix1, _pall_f32)
        by1_raw = vf.gather(b, iy1, _pall_f32)
        gx0_raw = vf.load_align(g, 0, dist=pl.LoadDist.BRC_B32)
        gy0_raw = vf.load_align(g, 1, dist=pl.LoadDist.BRC_B32)
        gx1_raw = vf.load_align(g, 2, dist=pl.LoadDist.BRC_B32)
        gy1_raw = vf.load_align(g, 3, dist=pl.LoadDist.BRC_B32)
        gw0 = vf.sub(gx1_raw, gx0_raw, p32_1)
        gh0 = vf.sub(gy1_raw, gy0_raw, p32_1)
        gw = vf.adds(gw0, eps, p32_1)
        gh = vf.adds(gh0, eps, p32_1)
        ag = vf.mul(gw, gh, p32_1)
        right = vf.min(bx1_raw, gx1_raw, p32_1)
        left = vf.max(bx0_raw, gx0_raw, p32_1)
        top = vf.min(by1_raw, gy1_raw, p32_1)
        bottom = vf.max(by0_raw, gy0_raw, p32_1)
        iw0 = vf.sub(right, left, p32_1)
        ih0 = vf.sub(top, bottom, p32_1)
        iw1 = vf.adds(iw0, delta, p32_1)
        ih1 = vf.adds(ih0, delta, p32_1)
        iw = vf.maxs(iw1, 0.0, p32_1)
        ih = vf.maxs(ih1, 0.0, p32_1)
        inter = vf.mul(iw, ih, p32_1)
        threshold = vf.full(1.0, dtype=pl.DT_FP32)
        tiny = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        tiny = vf.lt(ag, threshold, p32_1)
        scaled_numerator = vf.muls(inter, 1.8446744073709552e19, tiny)
        scaled_denominator = vf.muls(ag, 1.8446744073709552e19, tiny)
        numerator_for_div = vf.select(scaled_numerator, inter, tiny)
        denominator_for_div = vf.select(scaled_denominator, ag, tiny)
        direct_quotient = vf.div(numerator_for_div, denominator_for_div, p32_1)
        zero = vf.full(0.0, dtype=pl.DT_FP32)
        small_limit = vf.full(16.0, dtype=pl.DT_FP32)
        zero_quotient = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        positive_numerator = vf.create_mask(
            pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
        )
        bounded_numerator = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        recover_input = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        recover = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        zero_quotient = vf.eq(direct_quotient, zero, p32_1)
        positive_numerator = vf.gt(numerator_for_div, zero, p32_1)
        bounded_numerator = vf.lt(numerator_for_div, small_limit, p32_1)
        recover_input_1 = vf.and_(
            positive_numerator, bounded_numerator, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        recover_1 = vf.and_(
            recover_input_1, zero_quotient, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        positive_residual = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        exact_midpoint = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        odd = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        tie_up = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        unit_numerator = vf.muls(numerator_for_div, 1.8446744073709552e19, recover_1)
        unit_denominator = vf.muls(denominator_for_div, _ascr_k0, recover_1)
        unit_quotient = vf.div(unit_numerator, unit_denominator, recover_1)
        cast_limit = vf.full(1073741824.0, dtype=pl.DT_FP32)
        nonnegative_quotient = vf.create_mask(
            pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
        )
        below_cast_limit = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        finite_range = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        cast_guard = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        nonnegative_quotient = vf.ge(unit_quotient, zero, recover_1)
        below_cast_limit = vf.lt(unit_quotient, cast_limit, recover_1)
        finite_range_1 = vf.and_(
            nonnegative_quotient, below_cast_limit, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        cast_guard_1 = vf.and_(
            recover_1, finite_range_1, _pall_u8, mode=pl.MergeMode.ZEROING
        )
        lower = vf.astype(
            unit_quotient,
            cast_guard_1,
            dtype=pl.DT_INT32,
            round_mode=pl.VFRoundMode.CAST_FLOOR,
            saturate=pl.SaturateMode.OFF,
        )
        lower_float = vf.astype(
            lower, cast_guard_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        midpoint = vf.adds(lower_float, 0.5, cast_guard_1)
        negative_denominator = vf.muls(unit_denominator, -1.0, cast_guard_1)
        residual = vf.adds(unit_numerator, 0.0, cast_guard_1)
        residual = vf.mul_add_dst(negative_denominator, midpoint, cast_guard_1)
        positive_residual = vf.gt(residual, zero, cast_guard_1)
        exact_midpoint = vf.eq(residual, zero, cast_guard_1)
        one_int = vf.full(1, dtype=pl.DT_INT32)
        parity = vf.and_(lower, one_int, cast_guard_1)
        odd = vf.eq(parity, one_int, cast_guard_1)
        tie_up_1 = vf.and_(exact_midpoint, odd, _pall_u8, mode=pl.MergeMode.ZEROING)
        upper_float = vf.adds(lower_float, 1.0, cast_guard_1)
        residual_choice = vf.select(upper_float, lower_float, positive_residual)
        rounded_units = vf.select(upper_float, residual_choice, tie_up_1)
        restored_quotient = vf.muls(rounded_units, _ascr_k1, cast_guard_1)
        value = vf.select(restored_quotient, direct_quotient, cast_guard_1)
        vf.store_align(
            out + q,
            value,
            p32_1,
            data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
            block_stride=1,
        )


@pl.vector_function
def iou_batch_vf_f32_c_iof(
    b, g, out, valid, batch_rows, _ascr_k0, _ascr_k1, eps, delta
):
    _pall_u32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT32)
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    _pall_u8 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_UINT8)
    for q in pl.range(0, pl.max(valid, 0), 64):
        initial_bbox_live = pl.min(64, valid - q)
        bbox_live = initial_bbox_live
        bbox_wide_count = initial_bbox_live * 2
        bbox_p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        bbox_pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
        bbox_p32_1 = vf.update_mask(bbox_live, dtype=pl.DT_FP32)
        bbox_pwide_1 = vf.update_mask(bbox_wide_count, dtype=pl.DT_FP16)
        indices = vf.arange(0, dtype=pl.DT_UINT32)
        rows = vf.adds(indices, q, _pall_u32)
        last = vf.full(valid - 1, dtype=pl.DT_UINT32)
        safe = vf.min(rows, last, _pall_u32)
        offsets = vf.muls(safe, pl.const(8, pl.DT_UINT32), _pall_u32)
        iy0 = vf.adds(offsets, 1, _pall_u32)
        ix1 = vf.adds(offsets, 2, _pall_u32)
        iy1 = vf.adds(offsets, 3, _pall_u32)
        bx0_raw = vf.gather(b, offsets, _pall_f32)
        by0_raw = vf.gather(b, iy0, _pall_f32)
        bx1_raw = vf.gather(b, ix1, _pall_f32)
        by1_raw = vf.gather(b, iy1, _pall_f32)
        for gt_row in pl.range(0, pl.max(batch_rows, 0), 1):
            initial_live = pl.min(64, valid - q)
            live = initial_live
            wide_count = initial_live * 2
            packed_count = live
            p32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            p16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
            pwide = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
            p32_1 = vf.update_mask(live, dtype=pl.DT_FP32)
            p16_1 = vf.update_mask(packed_count, dtype=pl.DT_FP16)
            pwide_1 = vf.update_mask(wide_count, dtype=pl.DT_FP16)
            mul_2 = gt_row * 8
            gx0_raw = vf.load_align(g, mul_2, dist=pl.LoadDist.BRC_B32)
            gy0_raw = vf.load_align(g, mul_2 + 1, dist=pl.LoadDist.BRC_B32)
            gx1_raw = vf.load_align(g, mul_2 + 2, dist=pl.LoadDist.BRC_B32)
            gy1_raw = vf.load_align(g, mul_2 + 3, dist=pl.LoadDist.BRC_B32)
            gw0 = vf.sub(gx1_raw, gx0_raw, p32_1)
            gh0 = vf.sub(gy1_raw, gy0_raw, p32_1)
            gw = vf.adds(gw0, eps, p32_1)
            gh = vf.adds(gh0, eps, p32_1)
            ag = vf.mul(gw, gh, p32_1)
            right = vf.min(bx1_raw, gx1_raw, p32_1)
            left = vf.max(bx0_raw, gx0_raw, p32_1)
            top = vf.min(by1_raw, gy1_raw, p32_1)
            bottom = vf.max(by0_raw, gy0_raw, p32_1)
            iw0 = vf.sub(right, left, p32_1)
            ih0 = vf.sub(top, bottom, p32_1)
            iw1 = vf.adds(iw0, delta, p32_1)
            ih1 = vf.adds(ih0, delta, p32_1)
            iw = vf.maxs(iw1, 0.0, p32_1)
            ih = vf.maxs(ih1, 0.0, p32_1)
            inter = vf.mul(iw, ih, p32_1)
            threshold = vf.full(1.0, dtype=pl.DT_FP32)
            tiny = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            tiny = vf.lt(ag, threshold, p32_1)
            scaled_numerator = vf.muls(inter, 1.8446744073709552e19, tiny)
            scaled_denominator = vf.muls(ag, 1.8446744073709552e19, tiny)
            numerator_for_div = vf.select(scaled_numerator, inter, tiny)
            denominator_for_div = vf.select(scaled_denominator, ag, tiny)
            direct_quotient = vf.div(numerator_for_div, denominator_for_div, p32_1)
            zero = vf.full(0.0, dtype=pl.DT_FP32)
            small_limit = vf.full(16.0, dtype=pl.DT_FP32)
            zero_quotient = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            positive_numerator = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            bounded_numerator = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            recover_input = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            recover = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            zero_quotient = vf.eq(direct_quotient, zero, p32_1)
            positive_numerator = vf.gt(numerator_for_div, zero, p32_1)
            bounded_numerator = vf.lt(numerator_for_div, small_limit, p32_1)
            recover_input_1 = vf.and_(
                positive_numerator,
                bounded_numerator,
                _pall_u8,
                mode=pl.MergeMode.ZEROING,
            )
            recover_1 = vf.and_(
                recover_input_1, zero_quotient, _pall_u8, mode=pl.MergeMode.ZEROING
            )
            positive_residual = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            exact_midpoint = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            odd = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            tie_up = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            unit_numerator = vf.muls(
                numerator_for_div, 1.8446744073709552e19, recover_1
            )
            unit_denominator = vf.muls(denominator_for_div, _ascr_k0, recover_1)
            unit_quotient = vf.div(unit_numerator, unit_denominator, recover_1)
            cast_limit = vf.full(1073741824.0, dtype=pl.DT_FP32)
            nonnegative_quotient = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            below_cast_limit = vf.create_mask(
                pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32
            )
            finite_range = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            cast_guard = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
            nonnegative_quotient = vf.ge(unit_quotient, zero, recover_1)
            below_cast_limit = vf.lt(unit_quotient, cast_limit, recover_1)
            finite_range_1 = vf.and_(
                nonnegative_quotient,
                below_cast_limit,
                _pall_u8,
                mode=pl.MergeMode.ZEROING,
            )
            cast_guard_1 = vf.and_(
                recover_1, finite_range_1, _pall_u8, mode=pl.MergeMode.ZEROING
            )
            lower = vf.astype(
                unit_quotient,
                cast_guard_1,
                dtype=pl.DT_INT32,
                round_mode=pl.VFRoundMode.CAST_FLOOR,
                saturate=pl.SaturateMode.OFF,
            )
            lower_float = vf.astype(
                lower, cast_guard_1, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
            )
            midpoint = vf.adds(lower_float, 0.5, cast_guard_1)
            negative_denominator = vf.muls(unit_denominator, -1.0, cast_guard_1)
            residual = vf.adds(unit_numerator, 0.0, cast_guard_1)
            residual = vf.mul_add_dst(negative_denominator, midpoint, cast_guard_1)
            positive_residual = vf.gt(residual, zero, cast_guard_1)
            exact_midpoint = vf.eq(residual, zero, cast_guard_1)
            one_int = vf.full(1, dtype=pl.DT_INT32)
            parity = vf.and_(lower, one_int, cast_guard_1)
            odd = vf.eq(parity, one_int, cast_guard_1)
            tie_up_1 = vf.and_(exact_midpoint, odd, _pall_u8, mode=pl.MergeMode.ZEROING)
            upper_float = vf.adds(lower_float, 1.0, cast_guard_1)
            residual_choice = vf.select(upper_float, lower_float, positive_residual)
            rounded_units = vf.select(upper_float, residual_choice, tie_up_1)
            restored_quotient = vf.muls(rounded_units, _ascr_k1, cast_guard_1)
            value = vf.select(restored_quotient, direct_quotient, cast_guard_1)
            vf.store_align(
                out + (gt_row * 64 + q),
                value,
                p32_1,
                data_copy_mode=pl.DataCopyMode.DATA_BLOCK_COPY,
                block_stride=1,
            )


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
    tiling_key=IouKey,
    datatype={"bboxes": "io_dtype", "gtboxes": "io_dtype", "overlap": "io_dtype"},
    **_jit_arch_options,
)
def iou(
    bboxes: pl.Ptr[pl.DT_UINT8],
    gtboxes: pl.Ptr[pl.DT_UINT8],
    overlap: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: IouTiling,
):
    N = tiling.N
    M = tiling.M
    group_rows = tiling.group_rows
    groups_per_core = tiling.groups_per_core
    _ascr_k0 = tiling.k0
    _ascr_k1 = tiling.k1
    eps = tiling.eps
    delta = tiling.delta
    bboxes = pl.make_ptr(bboxes, io_dtype)
    gtboxes = pl.make_ptr(gtboxes, io_dtype)
    overlap = pl.make_ptr(overlap, io_dtype)
    if io_dtype == pl.DT_FP16:
        if Aligned == 1:
            N = tiling.N
            M = tiling.M
            group_rows = tiling.group_rows
            groups_per_core = tiling.groups_per_core
            with pl.section_vector():
                b_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[4, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[0],
                    mutex_ids=[0],
                    depth=1,
                )
                b = b_native.current()
                g_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[4, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[4096],
                    mutex_ids=[2],
                    depth=1,
                )
                g = g_native.current()
                o_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[8192],
                    mutex_ids=[4],
                    depth=1,
                )
                o = o_native.current()
                b_row_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[0],
                    mutex_ids=[0],
                    depth=1,
                )
                b_row = b_row_native.current()
                b_row_1_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[512],
                    mutex_ids=[0],
                    depth=1,
                )
                b_row_1 = b_row_1_native.current()
                b_row_2_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[1024],
                    mutex_ids=[0],
                    depth=1,
                )
                b_row_2 = b_row_2_native.current()
                b_row_3_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[1536],
                    mutex_ids=[0],
                    depth=1,
                )
                b_row_3 = b_row_3_native.current()
                g_row_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[4096],
                    mutex_ids=[2],
                    depth=1,
                )
                g_row = g_row_native.current()
                g_row_1_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[4608],
                    mutex_ids=[2],
                    depth=1,
                )
                g_row_1 = g_row_1_native.current()
                g_row_2_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[5120],
                    mutex_ids=[2],
                    depth=1,
                )
                g_row_2 = g_row_2_native.current()
                g_row_3_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[5632],
                    mutex_ids=[2],
                    depth=1,
                )
                g_row_3 = g_row_3_native.current()
                b_1_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[4, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[2048],
                    mutex_ids=[1],
                    depth=1,
                )
                b_1 = b_1_native.current()
                g_1_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[4, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[6144],
                    mutex_ids=[3],
                    depth=1,
                )
                g_1 = g_1_native.current()
                o_1_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[8704],
                    mutex_ids=[5],
                    depth=1,
                )
                o_1 = o_1_native.current()
                b_1_row_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[2048],
                    mutex_ids=[1],
                    depth=1,
                )
                b_1_row = b_1_row_native.current()
                b_1_row_1_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[2560],
                    mutex_ids=[1],
                    depth=1,
                )
                b_1_row_1 = b_1_row_1_native.current()
                b_1_row_2_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[3072],
                    mutex_ids=[1],
                    depth=1,
                )
                b_1_row_2 = b_1_row_2_native.current()
                b_1_row_3_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[3584],
                    mutex_ids=[1],
                    depth=1,
                )
                b_1_row_3 = b_1_row_3_native.current()
                g_1_row_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[6144],
                    mutex_ids=[3],
                    depth=1,
                )
                g_1_row = g_1_row_native.current()
                g_1_row_1_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[6656],
                    mutex_ids=[3],
                    depth=1,
                )
                g_1_row_1 = g_1_row_1_native.current()
                g_1_row_2_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[7168],
                    mutex_ids=[3],
                    depth=1,
                )
                g_1_row_2 = g_1_row_2_native.current()
                g_1_row_3_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[7680],
                    mutex_ids=[3],
                    depth=1,
                )
                g_1_row_3 = g_1_row_3_native.current()
                bboxes_gm = pl.make_tensor(
                    bboxes, [4, N], [N, pl.const(1, pl.DT_INT64)]
                )
                gtboxes_gm = pl.make_tensor(
                    gtboxes, [4, N], [N, pl.const(1, pl.DT_INT64)]
                )
                overlap_gm = pl.make_tensor(
                    overlap,
                    [N, 1],
                    [pl.const(1, pl.DT_INT64), pl.const(1, pl.DT_INT64)],
                )
                work = 0
                work = (N + 255) // 256
                bbuf_grp = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[4, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[0, 2048],
                    mutex_ids=[0, 1],
                    depth=2,
                )
                gbuf_grp = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[4, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[4096, 6144],
                    mutex_ids=[2, 3],
                    depth=2,
                )
                obuf_grp = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[8192, 8704],
                    mutex_ids=[4, 5],
                    depth=2,
                )
                slot = 0
                core = pl.astype(pl.get_block_idx(), pl.DT_INT64)
                flat = pl.make_tensor(overlap_gm, [1, N], [N, pl.const(1, pl.DT_INT64)])
                mul = core * groups_per_core
                min_ = pl.min((core + 1) * groups_per_core, work)
                for task in pl.range(mul, pl.max(min_, mul), 1):
                    start = task * 256
                    valid = pl.min(256, N - start)
                    if slot == 0:
                        add_2 = start + valid
                        pl.set_validshape(b_row, [1, pl.min(valid, 256)])
                        view_1_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                            1, pl.DT_INT64
                        )
                        view_1_ptr = pl.addptr(bboxes, view_1_offset)
                        view_1_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_1_compact = pl.make_tensor(
                            view_1_ptr,
                            [1, view_1_cols],
                            [view_1_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(b_row, view_1_compact, [0, 0])
                        pl.set_validshape(b_row, [1, 256])
                        pl.set_validshape(b_row_1, [1, pl.min(valid, 256)])
                        view_3_offset = pl.const(1, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_3_ptr = pl.addptr(bboxes, view_3_offset)
                        view_3_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_3_compact = pl.make_tensor(
                            view_3_ptr,
                            [1, view_3_cols],
                            [view_3_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(b_row_1, view_3_compact, [0, 0])
                        pl.set_validshape(b_row_1, [1, 256])
                        pl.set_validshape(b_row_2, [1, pl.min(valid, 256)])
                        view_5_offset = pl.const(2, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_5_ptr = pl.addptr(bboxes, view_5_offset)
                        view_5_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_5_compact = pl.make_tensor(
                            view_5_ptr,
                            [1, view_5_cols],
                            [view_5_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(b_row_2, view_5_compact, [0, 0])
                        pl.set_validshape(b_row_2, [1, 256])
                        pl.set_validshape(b_row_3, [1, pl.min(valid, 256)])
                        view_7_offset = pl.const(3, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_7_ptr = pl.addptr(bboxes, view_7_offset)
                        view_7_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_7_compact = pl.make_tensor(
                            view_7_ptr,
                            [1, view_7_cols],
                            [view_7_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(b_row_3, view_7_compact, [0, 0])
                        pl.set_validshape(b_row_3, [1, 256])
                        pl.set_validshape(g_row, [1, pl.min(valid, 256)])
                        view_9_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                            1, pl.DT_INT64
                        )
                        view_9_ptr = pl.addptr(gtboxes, view_9_offset)
                        view_9_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_9_compact = pl.make_tensor(
                            view_9_ptr,
                            [1, view_9_cols],
                            [view_9_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(g_row, view_9_compact, [0, 0])
                        pl.set_validshape(g_row, [1, 256])
                        pl.set_validshape(g_row_1, [1, pl.min(valid, 256)])
                        view_11_offset = pl.const(1, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_11_ptr = pl.addptr(gtboxes, view_11_offset)
                        view_11_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_11_compact = pl.make_tensor(
                            view_11_ptr,
                            [1, view_11_cols],
                            [view_11_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(g_row_1, view_11_compact, [0, 0])
                        pl.set_validshape(g_row_1, [1, 256])
                        pl.set_validshape(g_row_2, [1, pl.min(valid, 256)])
                        view_13_offset = pl.const(2, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_13_ptr = pl.addptr(gtboxes, view_13_offset)
                        view_13_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_13_compact = pl.make_tensor(
                            view_13_ptr,
                            [1, view_13_cols],
                            [view_13_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(g_row_2, view_13_compact, [0, 0])
                        pl.set_validshape(g_row_2, [1, 256])
                        pl.set_validshape(g_row_3, [1, pl.min(valid, 256)])
                        view_15_offset = pl.const(3, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_15_ptr = pl.addptr(gtboxes, view_15_offset)
                        view_15_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_15_compact = pl.make_tensor(
                            view_15_ptr,
                            [1, view_15_cols],
                            [view_15_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(g_row_3, view_15_compact, [0, 0])
                        pl.set_validshape(g_row_3, [1, 256])
                        if Mode == 0:
                            iou_vf_f16_a_iou(b, g, o, valid, eps, delta)
                        else:
                            iou_vf_f16_a_iof(b, g, o, valid, eps, delta)
                        sub_9 = add_2 - start
                        pl.set_validshape(o, [1, pl.min(valid, pl.min(sub_9, 256))])
                        view_16_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                            1, pl.DT_INT64
                        )
                        view_16_ptr = pl.addptr(overlap, view_16_offset)
                        view_16_cols = pl.const(0, pl.DT_INT64) + pl.min(
                            valid, pl.min(sub_9, 256)
                        )
                        view_16_compact = pl.make_tensor(
                            view_16_ptr,
                            [1, view_16_cols],
                            [view_16_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.store(view_16_compact, o, [0, 0])
                        pl.set_validshape(o, [1, 256])
                    else:
                        add_11 = start + valid
                        pl.set_validshape(b_1_row, [1, pl.min(valid, 256)])
                        view_19_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                            1, pl.DT_INT64
                        )
                        view_19_ptr = pl.addptr(bboxes, view_19_offset)
                        view_19_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_19_compact = pl.make_tensor(
                            view_19_ptr,
                            [1, view_19_cols],
                            [view_19_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(b_1_row, view_19_compact, [0, 0])
                        pl.set_validshape(b_1_row, [1, 256])
                        pl.set_validshape(b_1_row_1, [1, pl.min(valid, 256)])
                        view_21_offset = pl.const(1, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_21_ptr = pl.addptr(bboxes, view_21_offset)
                        view_21_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_21_compact = pl.make_tensor(
                            view_21_ptr,
                            [1, view_21_cols],
                            [view_21_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(b_1_row_1, view_21_compact, [0, 0])
                        pl.set_validshape(b_1_row_1, [1, 256])
                        pl.set_validshape(b_1_row_2, [1, pl.min(valid, 256)])
                        view_23_offset = pl.const(2, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_23_ptr = pl.addptr(bboxes, view_23_offset)
                        view_23_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_23_compact = pl.make_tensor(
                            view_23_ptr,
                            [1, view_23_cols],
                            [view_23_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(b_1_row_2, view_23_compact, [0, 0])
                        pl.set_validshape(b_1_row_2, [1, 256])
                        pl.set_validshape(b_1_row_3, [1, pl.min(valid, 256)])
                        view_25_offset = pl.const(3, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_25_ptr = pl.addptr(bboxes, view_25_offset)
                        view_25_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_25_compact = pl.make_tensor(
                            view_25_ptr,
                            [1, view_25_cols],
                            [view_25_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(b_1_row_3, view_25_compact, [0, 0])
                        pl.set_validshape(b_1_row_3, [1, 256])
                        pl.set_validshape(g_1_row, [1, pl.min(valid, 256)])
                        view_27_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                            1, pl.DT_INT64
                        )
                        view_27_ptr = pl.addptr(gtboxes, view_27_offset)
                        view_27_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_27_compact = pl.make_tensor(
                            view_27_ptr,
                            [1, view_27_cols],
                            [view_27_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(g_1_row, view_27_compact, [0, 0])
                        pl.set_validshape(g_1_row, [1, 256])
                        pl.set_validshape(g_1_row_1, [1, pl.min(valid, 256)])
                        view_29_offset = pl.const(1, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_29_ptr = pl.addptr(gtboxes, view_29_offset)
                        view_29_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_29_compact = pl.make_tensor(
                            view_29_ptr,
                            [1, view_29_cols],
                            [view_29_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(g_1_row_1, view_29_compact, [0, 0])
                        pl.set_validshape(g_1_row_1, [1, 256])
                        pl.set_validshape(g_1_row_2, [1, pl.min(valid, 256)])
                        view_31_offset = pl.const(2, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_31_ptr = pl.addptr(gtboxes, view_31_offset)
                        view_31_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_31_compact = pl.make_tensor(
                            view_31_ptr,
                            [1, view_31_cols],
                            [view_31_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(g_1_row_2, view_31_compact, [0, 0])
                        pl.set_validshape(g_1_row_2, [1, 256])
                        pl.set_validshape(g_1_row_3, [1, pl.min(valid, 256)])
                        view_33_offset = pl.const(3, pl.DT_INT64) * N + (
                            pl.const(0, pl.DT_INT64) + start
                        ) * pl.const(1, pl.DT_INT64)
                        view_33_ptr = pl.addptr(gtboxes, view_33_offset)
                        view_33_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                        view_33_compact = pl.make_tensor(
                            view_33_ptr,
                            [1, view_33_cols],
                            [view_33_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.load(g_1_row_3, view_33_compact, [0, 0])
                        pl.set_validshape(g_1_row_3, [1, 256])
                        if Mode == 0:
                            iou_vf_f16_a_iou(b_1, g_1, o_1, valid, eps, delta)
                        else:
                            iou_vf_f16_a_iof(b_1, g_1, o_1, valid, eps, delta)
                        sub_18 = add_11 - start
                        pl.set_validshape(o_1, [1, pl.min(valid, pl.min(sub_18, 256))])
                        view_34_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                            1, pl.DT_INT64
                        )
                        view_34_ptr = pl.addptr(overlap, view_34_offset)
                        view_34_cols = pl.const(0, pl.DT_INT64) + pl.min(
                            valid, pl.min(sub_18, 256)
                        )
                        view_34_compact = pl.make_tensor(
                            view_34_ptr,
                            [1, view_34_cols],
                            [view_34_cols, pl.const(1, pl.DT_INT64)],
                        )
                        pl.store(view_34_compact, o_1, [0, 0])
                        pl.set_validshape(o_1, [1, 256])
                    slot = slot + 1 & 1
        else:
            N = tiling.N
            M = tiling.M
            group_rows = tiling.group_rows
            groups_per_core = tiling.groups_per_core
            with pl.section_vector():
                b_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[256, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[0],
                    mutex_ids=[0],
                    depth=1,
                )
                b = b_native.current()
                g_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[16384],
                    mutex_ids=[2],
                    depth=1,
                )
                g = g_native.current()
                o_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[16448],
                    mutex_ids=[4],
                    depth=1,
                )
                o = o_native.current()
                b_1_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[256, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[8192],
                    mutex_ids=[1],
                    depth=1,
                )
                b_1 = b_1_native.current()
                g_1_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[16416],
                    mutex_ids=[3],
                    depth=1,
                )
                g_1 = g_1_native.current()
                o_1_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[16960],
                    mutex_ids=[5],
                    depth=1,
                )
                o_1 = o_1_native.current()
                b_2_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[64, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[17472],
                    mutex_ids=[6],
                    depth=1,
                )
                b_2 = b_2_native.current()
                g_2_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[8, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[21568],
                    mutex_ids=[8],
                    depth=1,
                )
                g_2 = g_2_native.current()
                o_2_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[8, 64],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[22080],
                    mutex_ids=[10],
                    depth=1,
                )
                o_2 = o_2_native.current()
                b_3_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[64, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[19520],
                    mutex_ids=[7],
                    depth=1,
                )
                b_3 = b_3_native.current()
                g_3_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[8, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[21824],
                    mutex_ids=[9],
                    depth=1,
                )
                g_3 = g_3_native.current()
                o_3_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[8, 64],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[23104],
                    mutex_ids=[11],
                    depth=1,
                )
                o_3 = o_3_native.current()
                b_4_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[256, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[0],
                    mutex_ids=[0],
                    depth=1,
                )
                b_4 = b_4_native.current()
                g_4_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[16384],
                    mutex_ids=[2],
                    depth=1,
                )
                g_4 = g_4_native.current()
                o_4_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[16448],
                    mutex_ids=[4],
                    depth=1,
                )
                o_4 = o_4_native.current()
                b_5_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[256, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[8192],
                    mutex_ids=[1],
                    depth=1,
                )
                b_5 = b_5_native.current()
                g_5_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[16416],
                    mutex_ids=[3],
                    depth=1,
                )
                g_5 = g_5_native.current()
                o_5_native = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[16960],
                    mutex_ids=[5],
                    depth=1,
                )
                o_5 = o_5_native.current()
                bboxes_gm = pl.make_tensor(
                    bboxes, [N, 4], [pl.const(4, pl.DT_INT64), pl.const(1, pl.DT_INT64)]
                )
                gtboxes_gm = pl.make_tensor(
                    gtboxes,
                    [M, 4],
                    [pl.const(4, pl.DT_INT64), pl.const(1, pl.DT_INT64)],
                )
                overlap_gm = pl.make_tensor(
                    overlap, [M, N], [N, pl.const(1, pl.DT_INT64)]
                )
                work = 0
                if N > 256:
                    work = (N * M + 255) // 256
                else:
                    work = (M + group_rows - 1) // group_rows
                bbuf_grp = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[256, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[0, 8192],
                    mutex_ids=[0, 1],
                    depth=2,
                )
                gbuf_grp = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[16384, 16416],
                    mutex_ids=[2, 3],
                    depth=2,
                )
                obuf_grp = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[1, 256],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[16448, 16960],
                    mutex_ids=[4, 5],
                    depth=2,
                )
                bbatch_grp = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[64, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[17472, 19520],
                    mutex_ids=[6, 7],
                    depth=2,
                )
                gbatch_grp = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[8, 16],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[21568, 21824],
                    mutex_ids=[8, 9],
                    depth=2,
                )
                obatch_grp = pl.make_tile_group(
                    type=pl.TileType(
                        shape=[8, 64],
                        dtype=pl.DT_FP16,
                        target_memory=pl.MemorySpace.Vec,
                    ),
                    addrs=[22080, 23104],
                    mutex_ids=[10, 11],
                    depth=2,
                )
                slot = 0
                core = pl.astype(pl.get_block_idx(), pl.DT_INT64)
                if N > 256:
                    mul_1 = core * groups_per_core
                    min_ = pl.min((core + 1) * groups_per_core, work)
                    for flat_task in pl.range(mul_1, pl.max(min_, mul_1), 1):
                        flat_task_i64 = pl.astype(flat_task, pl.DT_INT64)
                        begin = flat_task_i64 * 256
                        end = pl.min(begin + 256, N * M)
                        div_2 = begin // N
                        add_4 = (end - 1) // N + 1
                        for flat_row in pl.range(div_2, pl.max(add_4, div_2), 1):
                            row = pl.astype(flat_row, pl.DT_INT64)
                            mul_4 = row * N
                            start = pl.max(0, begin - mul_4)
                            min_1 = pl.min(end - mul_4, N)
                            valid = min_1 - start
                            if slot == 0:
                                pl.set_validshape(b, [valid, 4])
                                pl.load(b, bboxes_gm, [start, 0])
                                pl.set_validshape(b, [256, 16])
                                pl.set_validshape(g, [1, 4])
                                view_3_offset = (
                                    pl.const(0, pl.DT_INT64) + row
                                ) * pl.const(4, pl.DT_INT64)
                                view_3_ptr = pl.addptr(gtboxes, view_3_offset)
                                view_3_cols = pl.const(4, pl.DT_INT64)
                                view_3_compact = pl.make_tensor(
                                    view_3_ptr,
                                    [1, view_3_cols],
                                    [view_3_cols, pl.const(1, pl.DT_INT64)],
                                )
                                pl.load(g, view_3_compact, [0, 0])
                                pl.set_validshape(g, [1, 16])
                                if Mode == 0:
                                    iou_vf_f16_c_iou(b, g, o, valid, eps, delta)
                                else:
                                    iou_vf_f16_c_iof(b, g, o, valid, eps, delta)
                                sub_7 = min_1 - start
                                pl.set_validshape(
                                    o, [1, pl.min(valid, pl.min(sub_7, 256))]
                                )
                                view_4_offset = (pl.const(0, pl.DT_INT64) + row) * N + (
                                    pl.const(0, pl.DT_INT64) + start
                                ) * pl.const(1, pl.DT_INT64)
                                view_4_ptr = pl.addptr(overlap, view_4_offset)
                                view_4_cols = pl.const(0, pl.DT_INT64) + pl.min(
                                    valid, pl.min(sub_7, 256)
                                )
                                view_4_compact = pl.make_tensor(
                                    view_4_ptr,
                                    [1, view_4_cols],
                                    [view_4_cols, pl.const(1, pl.DT_INT64)],
                                )
                                pl.store(view_4_compact, o, [0, 0])
                                pl.set_validshape(o, [1, 256])
                            else:
                                pl.set_validshape(b_1, [valid, 4])
                                pl.load(b_1, bboxes_gm, [start, 0])
                                pl.set_validshape(b_1, [256, 16])
                                pl.set_validshape(g_1, [1, 4])
                                view_9_offset = (
                                    pl.const(0, pl.DT_INT64) + row
                                ) * pl.const(4, pl.DT_INT64)
                                view_9_ptr = pl.addptr(gtboxes, view_9_offset)
                                view_9_cols = pl.const(4, pl.DT_INT64)
                                view_9_compact = pl.make_tensor(
                                    view_9_ptr,
                                    [1, view_9_cols],
                                    [view_9_cols, pl.const(1, pl.DT_INT64)],
                                )
                                pl.load(g_1, view_9_compact, [0, 0])
                                pl.set_validshape(g_1, [1, 16])
                                if Mode == 0:
                                    iou_vf_f16_c_iou(b_1, g_1, o_1, valid, eps, delta)
                                else:
                                    iou_vf_f16_c_iof(b_1, g_1, o_1, valid, eps, delta)
                                sub_11 = min_1 - start
                                pl.set_validshape(
                                    o_1, [1, pl.min(valid, pl.min(sub_11, 256))]
                                )
                                view_10_offset = (
                                    pl.const(0, pl.DT_INT64) + row
                                ) * N + (pl.const(0, pl.DT_INT64) + start) * pl.const(
                                    1, pl.DT_INT64
                                )
                                view_10_ptr = pl.addptr(overlap, view_10_offset)
                                view_10_cols = pl.const(0, pl.DT_INT64) + pl.min(
                                    valid, pl.min(sub_11, 256)
                                )
                                view_10_compact = pl.make_tensor(
                                    view_10_ptr,
                                    [1, view_10_cols],
                                    [view_10_cols, pl.const(1, pl.DT_INT64)],
                                )
                                pl.store(view_10_compact, o_1, [0, 0])
                                pl.set_validshape(o_1, [1, 256])
                            slot = slot + 1 & 1
                else:
                    fast = 0
                    if N > 0:
                        if N <= 64:
                            mod_1 = N & 15
                            if mod_1 == 0:
                                fast = 1
                    if fast == 1:
                        mul_6 = core * groups_per_core
                        min_2 = pl.min((core + 1) * groups_per_core, M)
                        for row0 in pl.range(mul_6, pl.max(min_2, mul_6), 8):
                            rows_in_batch = pl.min(
                                8, pl.min((core + 1) * groups_per_core, M) - row0
                            )
                            if slot == 0:
                                pl.set_validshape(b_2, [N, 4])
                                pl.load(b_2, bboxes_gm, [0, 0])
                                pl.set_validshape(b_2, [64, 16])
                                add_16 = row0 + rows_in_batch
                                pl.set_validshape(g_2, [rows_in_batch, 4])
                                pl.load(g_2, gtboxes_gm, [row0, 0])
                                pl.set_validshape(g_2, [8, 16])
                                if Mode == 0:
                                    iou_batch_vf_f16_c_iou(
                                        b_2,
                                        g_2,
                                        o_2,
                                        pl.astype(N, pl.DT_UINT32),
                                        pl.astype(rows_in_batch, pl.DT_UINT32),
                                        eps,
                                        delta,
                                    )
                                else:
                                    iou_batch_vf_f16_c_iof(
                                        b_2,
                                        g_2,
                                        o_2,
                                        pl.astype(N, pl.DT_UINT32),
                                        pl.astype(rows_in_batch, pl.DT_UINT32),
                                        eps,
                                        delta,
                                    )
                                sub_14 = add_16 - row0
                                pl.set_validshape(
                                    o_2,
                                    [
                                        pl.min(rows_in_batch, pl.min(sub_14, 8)),
                                        pl.min(N, pl.min(N, 64)),
                                    ],
                                )
                                pl.store(overlap_gm, o_2, [row0, 0])
                                pl.set_validshape(o_2, [8, 64])
                            else:
                                pl.set_validshape(b_3, [N, 4])
                                pl.load(b_3, bboxes_gm, [0, 0])
                                pl.set_validshape(b_3, [64, 16])
                                add_18 = row0 + rows_in_batch
                                pl.set_validshape(g_3, [rows_in_batch, 4])
                                pl.load(g_3, gtboxes_gm, [row0, 0])
                                pl.set_validshape(g_3, [8, 16])
                                if Mode == 0:
                                    iou_batch_vf_f16_c_iou(
                                        b_3,
                                        g_3,
                                        o_3,
                                        pl.astype(N, pl.DT_UINT32),
                                        pl.astype(rows_in_batch, pl.DT_UINT32),
                                        eps,
                                        delta,
                                    )
                                else:
                                    iou_batch_vf_f16_c_iof(
                                        b_3,
                                        g_3,
                                        o_3,
                                        pl.astype(N, pl.DT_UINT32),
                                        pl.astype(rows_in_batch, pl.DT_UINT32),
                                        eps,
                                        delta,
                                    )
                                sub_16 = add_18 - row0
                                pl.set_validshape(
                                    o_3,
                                    [
                                        pl.min(rows_in_batch, pl.min(sub_16, 8)),
                                        pl.min(N, pl.min(N, 64)),
                                    ],
                                )
                                pl.store(overlap_gm, o_3, [row0, 0])
                                pl.set_validshape(o_3, [8, 64])
                            slot = slot + 1 & 1
                    else:
                        mul_9 = core * groups_per_core
                        min_4 = pl.min((core + 1) * groups_per_core, work)
                        for group in pl.range(mul_9, pl.max(min_4, mul_9), 1):
                            mul_11 = group * group_rows
                            min_5 = pl.min((group + 1) * group_rows, M)
                            for row_1 in pl.range(mul_11, pl.max(min_5, mul_11), 1):
                                for start_1 in pl.range(0, pl.max(N, 0), 256):
                                    valid_1 = pl.min(256, N - start_1)
                                    if slot == 0:
                                        add_23 = start_1 + valid_1
                                        pl.set_validshape(b_4, [valid_1, 4])
                                        pl.load(b_4, bboxes_gm, [start_1, 0])
                                        pl.set_validshape(b_4, [256, 16])
                                        pl.set_validshape(g_4, [1, 4])
                                        view_25_offset = (
                                            pl.const(0, pl.DT_INT64) + row_1
                                        ) * pl.const(4, pl.DT_INT64)
                                        view_25_ptr = pl.addptr(gtboxes, view_25_offset)
                                        view_25_cols = pl.const(4, pl.DT_INT64)
                                        view_25_compact = pl.make_tensor(
                                            view_25_ptr,
                                            [1, view_25_cols],
                                            [view_25_cols, pl.const(1, pl.DT_INT64)],
                                        )
                                        pl.load(g_4, view_25_compact, [0, 0])
                                        pl.set_validshape(g_4, [1, 16])
                                        if Mode == 0:
                                            iou_vf_f16_c_iou(
                                                b_4, g_4, o_4, valid_1, eps, delta
                                            )
                                        else:
                                            iou_vf_f16_c_iof(
                                                b_4, g_4, o_4, valid_1, eps, delta
                                            )
                                        sub_21 = add_23 - start_1
                                        pl.set_validshape(
                                            o_4,
                                            [1, pl.min(valid_1, pl.min(sub_21, 256))],
                                        )
                                        view_26_offset = (
                                            pl.const(0, pl.DT_INT64) + row_1
                                        ) * N + (
                                            pl.const(0, pl.DT_INT64) + start_1
                                        ) * pl.const(1, pl.DT_INT64)
                                        view_26_ptr = pl.addptr(overlap, view_26_offset)
                                        view_26_cols = pl.const(
                                            0, pl.DT_INT64
                                        ) + pl.min(valid_1, pl.min(sub_21, 256))
                                        view_26_compact = pl.make_tensor(
                                            view_26_ptr,
                                            [1, view_26_cols],
                                            [view_26_cols, pl.const(1, pl.DT_INT64)],
                                        )
                                        pl.store(view_26_compact, o_4, [0, 0])
                                        pl.set_validshape(o_4, [1, 256])
                                    else:
                                        add_27 = start_1 + valid_1
                                        pl.set_validshape(b_5, [valid_1, 4])
                                        pl.load(b_5, bboxes_gm, [start_1, 0])
                                        pl.set_validshape(b_5, [256, 16])
                                        pl.set_validshape(g_5, [1, 4])
                                        view_31_offset = (
                                            pl.const(0, pl.DT_INT64) + row_1
                                        ) * pl.const(4, pl.DT_INT64)
                                        view_31_ptr = pl.addptr(gtboxes, view_31_offset)
                                        view_31_cols = pl.const(4, pl.DT_INT64)
                                        view_31_compact = pl.make_tensor(
                                            view_31_ptr,
                                            [1, view_31_cols],
                                            [view_31_cols, pl.const(1, pl.DT_INT64)],
                                        )
                                        pl.load(g_5, view_31_compact, [0, 0])
                                        pl.set_validshape(g_5, [1, 16])
                                        if Mode == 0:
                                            iou_vf_f16_c_iou(
                                                b_5, g_5, o_5, valid_1, eps, delta
                                            )
                                        else:
                                            iou_vf_f16_c_iof(
                                                b_5, g_5, o_5, valid_1, eps, delta
                                            )
                                        sub_25 = add_27 - start_1
                                        pl.set_validshape(
                                            o_5,
                                            [1, pl.min(valid_1, pl.min(sub_25, 256))],
                                        )
                                        view_32_offset = (
                                            pl.const(0, pl.DT_INT64) + row_1
                                        ) * N + (
                                            pl.const(0, pl.DT_INT64) + start_1
                                        ) * pl.const(1, pl.DT_INT64)
                                        view_32_ptr = pl.addptr(overlap, view_32_offset)
                                        view_32_cols = pl.const(
                                            0, pl.DT_INT64
                                        ) + pl.min(valid_1, pl.min(sub_25, 256))
                                        view_32_compact = pl.make_tensor(
                                            view_32_ptr,
                                            [1, view_32_cols],
                                            [view_32_cols, pl.const(1, pl.DT_INT64)],
                                        )
                                        pl.store(view_32_compact, o_5, [0, 0])
                                        pl.set_validshape(o_5, [1, 256])
                                    slot = slot + 1 & 1
    elif Aligned == 1:
        N = tiling.N
        M = tiling.M
        group_rows = tiling.group_rows
        groups_per_core = tiling.groups_per_core
        _ascr_k0 = tiling.k0
        _ascr_k1 = tiling.k1
        with pl.section_vector():
            b_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[0],
                mutex_ids=[0],
                depth=1,
            )
            b = b_native.current()
            g_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[8192],
                mutex_ids=[2],
                depth=1,
            )
            g = g_native.current()
            o_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[16384],
                mutex_ids=[4],
                depth=1,
            )
            o = o_native.current()
            b_row_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[0],
                mutex_ids=[0],
                depth=1,
            )
            b_row = b_row_native.current()
            b_row_1_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[1024],
                mutex_ids=[0],
                depth=1,
            )
            b_row_1 = b_row_1_native.current()
            b_row_2_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[2048],
                mutex_ids=[0],
                depth=1,
            )
            b_row_2 = b_row_2_native.current()
            b_row_3_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[3072],
                mutex_ids=[0],
                depth=1,
            )
            b_row_3 = b_row_3_native.current()
            g_row_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[8192],
                mutex_ids=[2],
                depth=1,
            )
            g_row = g_row_native.current()
            g_row_1_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[9216],
                mutex_ids=[2],
                depth=1,
            )
            g_row_1 = g_row_1_native.current()
            g_row_2_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[10240],
                mutex_ids=[2],
                depth=1,
            )
            g_row_2 = g_row_2_native.current()
            g_row_3_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[11264],
                mutex_ids=[2],
                depth=1,
            )
            g_row_3 = g_row_3_native.current()
            b_1_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[4096],
                mutex_ids=[1],
                depth=1,
            )
            b_1 = b_1_native.current()
            g_1_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[12288],
                mutex_ids=[3],
                depth=1,
            )
            g_1 = g_1_native.current()
            o_1_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[17408],
                mutex_ids=[5],
                depth=1,
            )
            o_1 = o_1_native.current()
            b_1_row_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[4096],
                mutex_ids=[1],
                depth=1,
            )
            b_1_row = b_1_row_native.current()
            b_1_row_1_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[5120],
                mutex_ids=[1],
                depth=1,
            )
            b_1_row_1 = b_1_row_1_native.current()
            b_1_row_2_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[6144],
                mutex_ids=[1],
                depth=1,
            )
            b_1_row_2 = b_1_row_2_native.current()
            b_1_row_3_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[7168],
                mutex_ids=[1],
                depth=1,
            )
            b_1_row_3 = b_1_row_3_native.current()
            g_1_row_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[12288],
                mutex_ids=[3],
                depth=1,
            )
            g_1_row = g_1_row_native.current()
            g_1_row_1_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[13312],
                mutex_ids=[3],
                depth=1,
            )
            g_1_row_1 = g_1_row_1_native.current()
            g_1_row_2_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[14336],
                mutex_ids=[3],
                depth=1,
            )
            g_1_row_2 = g_1_row_2_native.current()
            g_1_row_3_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[15360],
                mutex_ids=[3],
                depth=1,
            )
            g_1_row_3 = g_1_row_3_native.current()
            bboxes_gm = pl.make_tensor(bboxes, [4, N], [N, pl.const(1, pl.DT_INT64)])
            gtboxes_gm = pl.make_tensor(gtboxes, [4, N], [N, pl.const(1, pl.DT_INT64)])
            overlap_gm = pl.make_tensor(
                overlap, [N, 1], [pl.const(1, pl.DT_INT64), pl.const(1, pl.DT_INT64)]
            )
            work = 0
            work = (N + 255) // 256
            bbuf_grp = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[0, 4096],
                mutex_ids=[0, 1],
                depth=2,
            )
            gbuf_grp = pl.make_tile_group(
                type=pl.TileType(
                    shape=[4, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[8192, 12288],
                mutex_ids=[2, 3],
                depth=2,
            )
            obuf_grp = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[16384, 17408],
                mutex_ids=[4, 5],
                depth=2,
            )
            slot = 0
            core = pl.astype(pl.get_block_idx(), pl.DT_INT64)
            flat = pl.make_tensor(overlap_gm, [1, N], [N, pl.const(1, pl.DT_INT64)])
            mul = core * groups_per_core
            min_ = pl.min((core + 1) * groups_per_core, work)
            for task in pl.range(mul, pl.max(min_, mul), 1):
                start = task * 256
                valid = pl.min(256, N - start)
                if slot == 0:
                    add_2 = start + valid
                    pl.set_validshape(b_row, [1, pl.min(valid, 256)])
                    view_1_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                        1, pl.DT_INT64
                    )
                    view_1_ptr = pl.addptr(bboxes, view_1_offset)
                    view_1_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_1_compact = pl.make_tensor(
                        view_1_ptr,
                        [1, view_1_cols],
                        [view_1_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(b_row, view_1_compact, [0, 0])
                    pl.set_validshape(b_row, [1, 256])
                    pl.set_validshape(b_row_1, [1, pl.min(valid, 256)])
                    view_3_offset = pl.const(1, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_3_ptr = pl.addptr(bboxes, view_3_offset)
                    view_3_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_3_compact = pl.make_tensor(
                        view_3_ptr,
                        [1, view_3_cols],
                        [view_3_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(b_row_1, view_3_compact, [0, 0])
                    pl.set_validshape(b_row_1, [1, 256])
                    pl.set_validshape(b_row_2, [1, pl.min(valid, 256)])
                    view_5_offset = pl.const(2, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_5_ptr = pl.addptr(bboxes, view_5_offset)
                    view_5_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_5_compact = pl.make_tensor(
                        view_5_ptr,
                        [1, view_5_cols],
                        [view_5_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(b_row_2, view_5_compact, [0, 0])
                    pl.set_validshape(b_row_2, [1, 256])
                    pl.set_validshape(b_row_3, [1, pl.min(valid, 256)])
                    view_7_offset = pl.const(3, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_7_ptr = pl.addptr(bboxes, view_7_offset)
                    view_7_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_7_compact = pl.make_tensor(
                        view_7_ptr,
                        [1, view_7_cols],
                        [view_7_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(b_row_3, view_7_compact, [0, 0])
                    pl.set_validshape(b_row_3, [1, 256])
                    pl.set_validshape(g_row, [1, pl.min(valid, 256)])
                    view_9_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                        1, pl.DT_INT64
                    )
                    view_9_ptr = pl.addptr(gtboxes, view_9_offset)
                    view_9_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_9_compact = pl.make_tensor(
                        view_9_ptr,
                        [1, view_9_cols],
                        [view_9_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(g_row, view_9_compact, [0, 0])
                    pl.set_validshape(g_row, [1, 256])
                    pl.set_validshape(g_row_1, [1, pl.min(valid, 256)])
                    view_11_offset = pl.const(1, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_11_ptr = pl.addptr(gtboxes, view_11_offset)
                    view_11_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_11_compact = pl.make_tensor(
                        view_11_ptr,
                        [1, view_11_cols],
                        [view_11_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(g_row_1, view_11_compact, [0, 0])
                    pl.set_validshape(g_row_1, [1, 256])
                    pl.set_validshape(g_row_2, [1, pl.min(valid, 256)])
                    view_13_offset = pl.const(2, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_13_ptr = pl.addptr(gtboxes, view_13_offset)
                    view_13_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_13_compact = pl.make_tensor(
                        view_13_ptr,
                        [1, view_13_cols],
                        [view_13_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(g_row_2, view_13_compact, [0, 0])
                    pl.set_validshape(g_row_2, [1, 256])
                    pl.set_validshape(g_row_3, [1, pl.min(valid, 256)])
                    view_15_offset = pl.const(3, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_15_ptr = pl.addptr(gtboxes, view_15_offset)
                    view_15_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_15_compact = pl.make_tensor(
                        view_15_ptr,
                        [1, view_15_cols],
                        [view_15_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(g_row_3, view_15_compact, [0, 0])
                    pl.set_validshape(g_row_3, [1, 256])
                    if Mode == 0:
                        iou_vf_f32_a_iou(b, g, o, valid, _ascr_k0, _ascr_k1, eps, delta)
                    else:
                        iou_vf_f32_a_iof(b, g, o, valid, _ascr_k0, _ascr_k1, eps, delta)
                    sub_9 = add_2 - start
                    pl.set_validshape(o, [1, pl.min(valid, pl.min(sub_9, 256))])
                    view_16_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                        1, pl.DT_INT64
                    )
                    view_16_ptr = pl.addptr(overlap, view_16_offset)
                    view_16_cols = pl.const(0, pl.DT_INT64) + pl.min(
                        valid, pl.min(sub_9, 256)
                    )
                    view_16_compact = pl.make_tensor(
                        view_16_ptr,
                        [1, view_16_cols],
                        [view_16_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.store(view_16_compact, o, [0, 0])
                    pl.set_validshape(o, [1, 256])
                else:
                    add_11 = start + valid
                    pl.set_validshape(b_1_row, [1, pl.min(valid, 256)])
                    view_19_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                        1, pl.DT_INT64
                    )
                    view_19_ptr = pl.addptr(bboxes, view_19_offset)
                    view_19_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_19_compact = pl.make_tensor(
                        view_19_ptr,
                        [1, view_19_cols],
                        [view_19_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(b_1_row, view_19_compact, [0, 0])
                    pl.set_validshape(b_1_row, [1, 256])
                    pl.set_validshape(b_1_row_1, [1, pl.min(valid, 256)])
                    view_21_offset = pl.const(1, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_21_ptr = pl.addptr(bboxes, view_21_offset)
                    view_21_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_21_compact = pl.make_tensor(
                        view_21_ptr,
                        [1, view_21_cols],
                        [view_21_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(b_1_row_1, view_21_compact, [0, 0])
                    pl.set_validshape(b_1_row_1, [1, 256])
                    pl.set_validshape(b_1_row_2, [1, pl.min(valid, 256)])
                    view_23_offset = pl.const(2, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_23_ptr = pl.addptr(bboxes, view_23_offset)
                    view_23_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_23_compact = pl.make_tensor(
                        view_23_ptr,
                        [1, view_23_cols],
                        [view_23_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(b_1_row_2, view_23_compact, [0, 0])
                    pl.set_validshape(b_1_row_2, [1, 256])
                    pl.set_validshape(b_1_row_3, [1, pl.min(valid, 256)])
                    view_25_offset = pl.const(3, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_25_ptr = pl.addptr(bboxes, view_25_offset)
                    view_25_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_25_compact = pl.make_tensor(
                        view_25_ptr,
                        [1, view_25_cols],
                        [view_25_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(b_1_row_3, view_25_compact, [0, 0])
                    pl.set_validshape(b_1_row_3, [1, 256])
                    pl.set_validshape(g_1_row, [1, pl.min(valid, 256)])
                    view_27_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                        1, pl.DT_INT64
                    )
                    view_27_ptr = pl.addptr(gtboxes, view_27_offset)
                    view_27_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_27_compact = pl.make_tensor(
                        view_27_ptr,
                        [1, view_27_cols],
                        [view_27_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(g_1_row, view_27_compact, [0, 0])
                    pl.set_validshape(g_1_row, [1, 256])
                    pl.set_validshape(g_1_row_1, [1, pl.min(valid, 256)])
                    view_29_offset = pl.const(1, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_29_ptr = pl.addptr(gtboxes, view_29_offset)
                    view_29_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_29_compact = pl.make_tensor(
                        view_29_ptr,
                        [1, view_29_cols],
                        [view_29_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(g_1_row_1, view_29_compact, [0, 0])
                    pl.set_validshape(g_1_row_1, [1, 256])
                    pl.set_validshape(g_1_row_2, [1, pl.min(valid, 256)])
                    view_31_offset = pl.const(2, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_31_ptr = pl.addptr(gtboxes, view_31_offset)
                    view_31_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_31_compact = pl.make_tensor(
                        view_31_ptr,
                        [1, view_31_cols],
                        [view_31_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(g_1_row_2, view_31_compact, [0, 0])
                    pl.set_validshape(g_1_row_2, [1, 256])
                    pl.set_validshape(g_1_row_3, [1, pl.min(valid, 256)])
                    view_33_offset = pl.const(3, pl.DT_INT64) * N + (
                        pl.const(0, pl.DT_INT64) + start
                    ) * pl.const(1, pl.DT_INT64)
                    view_33_ptr = pl.addptr(gtboxes, view_33_offset)
                    view_33_cols = pl.const(0, pl.DT_INT64) + pl.min(valid, 256)
                    view_33_compact = pl.make_tensor(
                        view_33_ptr,
                        [1, view_33_cols],
                        [view_33_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.load(g_1_row_3, view_33_compact, [0, 0])
                    pl.set_validshape(g_1_row_3, [1, 256])
                    if Mode == 0:
                        iou_vf_f32_a_iou(
                            b_1, g_1, o_1, valid, _ascr_k0, _ascr_k1, eps, delta
                        )
                    else:
                        iou_vf_f32_a_iof(
                            b_1, g_1, o_1, valid, _ascr_k0, _ascr_k1, eps, delta
                        )
                    sub_18 = add_11 - start
                    pl.set_validshape(o_1, [1, pl.min(valid, pl.min(sub_18, 256))])
                    view_34_offset = (pl.const(0, pl.DT_INT64) + start) * pl.const(
                        1, pl.DT_INT64
                    )
                    view_34_ptr = pl.addptr(overlap, view_34_offset)
                    view_34_cols = pl.const(0, pl.DT_INT64) + pl.min(
                        valid, pl.min(sub_18, 256)
                    )
                    view_34_compact = pl.make_tensor(
                        view_34_ptr,
                        [1, view_34_cols],
                        [view_34_cols, pl.const(1, pl.DT_INT64)],
                    )
                    pl.store(view_34_compact, o_1, [0, 0])
                    pl.set_validshape(o_1, [1, 256])
                slot = slot + 1 & 1
    else:
        N = tiling.N
        M = tiling.M
        group_rows = tiling.group_rows
        groups_per_core = tiling.groups_per_core
        _ascr_k0 = tiling.k0
        _ascr_k1 = tiling.k1
        with pl.section_vector():
            b_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[0],
                mutex_ids=[0],
                depth=1,
            )
            b = b_native.current()
            g_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[16384],
                mutex_ids=[2],
                depth=1,
            )
            g = g_native.current()
            o_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[16448],
                mutex_ids=[4],
                depth=1,
            )
            o = o_native.current()
            b_1_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[8192],
                mutex_ids=[1],
                depth=1,
            )
            b_1 = b_1_native.current()
            g_1_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[16416],
                mutex_ids=[3],
                depth=1,
            )
            g_1 = g_1_native.current()
            o_1_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[17472],
                mutex_ids=[5],
                depth=1,
            )
            o_1 = o_1_native.current()
            b_2_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[64, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[18496],
                mutex_ids=[6],
                depth=1,
            )
            b_2 = b_2_native.current()
            g_2_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[8, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[22592],
                mutex_ids=[8],
                depth=1,
            )
            g_2 = g_2_native.current()
            o_2_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[8, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[23104],
                mutex_ids=[10],
                depth=1,
            )
            o_2 = o_2_native.current()
            b_3_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[64, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[20544],
                mutex_ids=[7],
                depth=1,
            )
            b_3 = b_3_native.current()
            g_3_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[8, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[22848],
                mutex_ids=[9],
                depth=1,
            )
            g_3 = g_3_native.current()
            o_3_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[8, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[25152],
                mutex_ids=[11],
                depth=1,
            )
            o_3 = o_3_native.current()
            b_4_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[0],
                mutex_ids=[0],
                depth=1,
            )
            b_4 = b_4_native.current()
            g_4_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[16384],
                mutex_ids=[2],
                depth=1,
            )
            g_4 = g_4_native.current()
            o_4_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[16448],
                mutex_ids=[4],
                depth=1,
            )
            o_4 = o_4_native.current()
            b_5_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[8192],
                mutex_ids=[1],
                depth=1,
            )
            b_5 = b_5_native.current()
            g_5_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[16416],
                mutex_ids=[3],
                depth=1,
            )
            g_5 = g_5_native.current()
            o_5_native = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[17472],
                mutex_ids=[5],
                depth=1,
            )
            o_5 = o_5_native.current()
            bboxes_gm = pl.make_tensor(
                bboxes, [N, 4], [pl.const(4, pl.DT_INT64), pl.const(1, pl.DT_INT64)]
            )
            gtboxes_gm = pl.make_tensor(
                gtboxes, [M, 4], [pl.const(4, pl.DT_INT64), pl.const(1, pl.DT_INT64)]
            )
            overlap_gm = pl.make_tensor(overlap, [M, N], [N, pl.const(1, pl.DT_INT64)])
            work = 0
            if N > 256:
                work = (N * M + 255) // 256
            else:
                work = (M + group_rows - 1) // group_rows
            bbuf_grp = pl.make_tile_group(
                type=pl.TileType(
                    shape=[256, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[0, 8192],
                mutex_ids=[0, 1],
                depth=2,
            )
            gbuf_grp = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[16384, 16416],
                mutex_ids=[2, 3],
                depth=2,
            )
            obuf_grp = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 256], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[16448, 17472],
                mutex_ids=[4, 5],
                depth=2,
            )
            bbatch_grp = pl.make_tile_group(
                type=pl.TileType(
                    shape=[64, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[18496, 20544],
                mutex_ids=[6, 7],
                depth=2,
            )
            gbatch_grp = pl.make_tile_group(
                type=pl.TileType(
                    shape=[8, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[22592, 22848],
                mutex_ids=[8, 9],
                depth=2,
            )
            obatch_grp = pl.make_tile_group(
                type=pl.TileType(
                    shape=[8, 64], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[23104, 25152],
                mutex_ids=[10, 11],
                depth=2,
            )
            slot = 0
            core = pl.astype(pl.get_block_idx(), pl.DT_INT64)
            if N > 256:
                mul_1 = core * groups_per_core
                min_ = pl.min((core + 1) * groups_per_core, work)
                for flat_task in pl.range(mul_1, pl.max(min_, mul_1), 1):
                    flat_task_i64 = pl.astype(flat_task, pl.DT_INT64)
                    begin = flat_task_i64 * 256
                    end = pl.min(begin + 256, N * M)
                    div_2 = begin // N
                    add_4 = (end - 1) // N + 1
                    for flat_row in pl.range(div_2, pl.max(add_4, div_2), 1):
                        row = pl.astype(flat_row, pl.DT_INT64)
                        mul_4 = row * N
                        start = pl.max(0, begin - mul_4)
                        min_1 = pl.min(end - mul_4, N)
                        valid = min_1 - start
                        if slot == 0:
                            pl.set_validshape(b, [valid, 4])
                            pl.load(b, bboxes_gm, [start, 0])
                            pl.set_validshape(b, [256, 8])
                            pl.set_validshape(g, [1, 4])
                            view_3_offset = (pl.const(0, pl.DT_INT64) + row) * pl.const(
                                4, pl.DT_INT64
                            )
                            view_3_ptr = pl.addptr(gtboxes, view_3_offset)
                            view_3_cols = pl.const(4, pl.DT_INT64)
                            view_3_compact = pl.make_tensor(
                                view_3_ptr,
                                [1, view_3_cols],
                                [view_3_cols, pl.const(1, pl.DT_INT64)],
                            )
                            pl.load(g, view_3_compact, [0, 0])
                            pl.set_validshape(g, [1, 8])
                            if Mode == 0:
                                iou_vf_f32_c_iou(
                                    b, g, o, valid, _ascr_k0, _ascr_k1, eps, delta
                                )
                            else:
                                iou_vf_f32_c_iof(
                                    b, g, o, valid, _ascr_k0, _ascr_k1, eps, delta
                                )
                            sub_7 = min_1 - start
                            pl.set_validshape(o, [1, pl.min(valid, pl.min(sub_7, 256))])
                            view_4_offset = (pl.const(0, pl.DT_INT64) + row) * N + (
                                pl.const(0, pl.DT_INT64) + start
                            ) * pl.const(1, pl.DT_INT64)
                            view_4_ptr = pl.addptr(overlap, view_4_offset)
                            view_4_cols = pl.const(0, pl.DT_INT64) + pl.min(
                                valid, pl.min(sub_7, 256)
                            )
                            view_4_compact = pl.make_tensor(
                                view_4_ptr,
                                [1, view_4_cols],
                                [view_4_cols, pl.const(1, pl.DT_INT64)],
                            )
                            pl.store(view_4_compact, o, [0, 0])
                            pl.set_validshape(o, [1, 256])
                        else:
                            pl.set_validshape(b_1, [valid, 4])
                            pl.load(b_1, bboxes_gm, [start, 0])
                            pl.set_validshape(b_1, [256, 8])
                            pl.set_validshape(g_1, [1, 4])
                            view_9_offset = (pl.const(0, pl.DT_INT64) + row) * pl.const(
                                4, pl.DT_INT64
                            )
                            view_9_ptr = pl.addptr(gtboxes, view_9_offset)
                            view_9_cols = pl.const(4, pl.DT_INT64)
                            view_9_compact = pl.make_tensor(
                                view_9_ptr,
                                [1, view_9_cols],
                                [view_9_cols, pl.const(1, pl.DT_INT64)],
                            )
                            pl.load(g_1, view_9_compact, [0, 0])
                            pl.set_validshape(g_1, [1, 8])
                            if Mode == 0:
                                iou_vf_f32_c_iou(
                                    b_1, g_1, o_1, valid, _ascr_k0, _ascr_k1, eps, delta
                                )
                            else:
                                iou_vf_f32_c_iof(
                                    b_1, g_1, o_1, valid, _ascr_k0, _ascr_k1, eps, delta
                                )
                            sub_11 = min_1 - start
                            pl.set_validshape(
                                o_1, [1, pl.min(valid, pl.min(sub_11, 256))]
                            )
                            view_10_offset = (pl.const(0, pl.DT_INT64) + row) * N + (
                                pl.const(0, pl.DT_INT64) + start
                            ) * pl.const(1, pl.DT_INT64)
                            view_10_ptr = pl.addptr(overlap, view_10_offset)
                            view_10_cols = pl.const(0, pl.DT_INT64) + pl.min(
                                valid, pl.min(sub_11, 256)
                            )
                            view_10_compact = pl.make_tensor(
                                view_10_ptr,
                                [1, view_10_cols],
                                [view_10_cols, pl.const(1, pl.DT_INT64)],
                            )
                            pl.store(view_10_compact, o_1, [0, 0])
                            pl.set_validshape(o_1, [1, 256])
                        slot = slot + 1 & 1
            else:
                fast = 0
                if N > 0:
                    if N <= 64:
                        mod_1 = N & 7
                        if mod_1 == 0:
                            fast = 1
                if fast == 1:
                    mul_6 = core * groups_per_core
                    min_2 = pl.min((core + 1) * groups_per_core, M)
                    for row0 in pl.range(mul_6, pl.max(min_2, mul_6), 8):
                        rows_in_batch = pl.min(
                            8, pl.min((core + 1) * groups_per_core, M) - row0
                        )
                        if slot == 0:
                            pl.set_validshape(b_2, [N, 4])
                            pl.load(b_2, bboxes_gm, [0, 0])
                            pl.set_validshape(b_2, [64, 8])
                            add_16 = row0 + rows_in_batch
                            pl.set_validshape(g_2, [rows_in_batch, 4])
                            pl.load(g_2, gtboxes_gm, [row0, 0])
                            pl.set_validshape(g_2, [8, 8])
                            if Mode == 0:
                                iou_batch_vf_f32_c_iou(
                                    b_2,
                                    g_2,
                                    o_2,
                                    pl.astype(N, pl.DT_UINT32),
                                    pl.astype(rows_in_batch, pl.DT_UINT32),
                                    _ascr_k0,
                                    _ascr_k1,
                                    eps,
                                    delta,
                                )
                            else:
                                iou_batch_vf_f32_c_iof(
                                    b_2,
                                    g_2,
                                    o_2,
                                    pl.astype(N, pl.DT_UINT32),
                                    pl.astype(rows_in_batch, pl.DT_UINT32),
                                    _ascr_k0,
                                    _ascr_k1,
                                    eps,
                                    delta,
                                )
                            sub_14 = add_16 - row0
                            pl.set_validshape(
                                o_2,
                                [
                                    pl.min(rows_in_batch, pl.min(sub_14, 8)),
                                    pl.min(N, pl.min(N, 64)),
                                ],
                            )
                            pl.store(overlap_gm, o_2, [row0, 0])
                            pl.set_validshape(o_2, [8, 64])
                        else:
                            pl.set_validshape(b_3, [N, 4])
                            pl.load(b_3, bboxes_gm, [0, 0])
                            pl.set_validshape(b_3, [64, 8])
                            add_18 = row0 + rows_in_batch
                            pl.set_validshape(g_3, [rows_in_batch, 4])
                            pl.load(g_3, gtboxes_gm, [row0, 0])
                            pl.set_validshape(g_3, [8, 8])
                            if Mode == 0:
                                iou_batch_vf_f32_c_iou(
                                    b_3,
                                    g_3,
                                    o_3,
                                    pl.astype(N, pl.DT_UINT32),
                                    pl.astype(rows_in_batch, pl.DT_UINT32),
                                    _ascr_k0,
                                    _ascr_k1,
                                    eps,
                                    delta,
                                )
                            else:
                                iou_batch_vf_f32_c_iof(
                                    b_3,
                                    g_3,
                                    o_3,
                                    pl.astype(N, pl.DT_UINT32),
                                    pl.astype(rows_in_batch, pl.DT_UINT32),
                                    _ascr_k0,
                                    _ascr_k1,
                                    eps,
                                    delta,
                                )
                            sub_16 = add_18 - row0
                            pl.set_validshape(
                                o_3,
                                [
                                    pl.min(rows_in_batch, pl.min(sub_16, 8)),
                                    pl.min(N, pl.min(N, 64)),
                                ],
                            )
                            pl.store(overlap_gm, o_3, [row0, 0])
                            pl.set_validshape(o_3, [8, 64])
                        slot = slot + 1 & 1
                else:
                    mul_9 = core * groups_per_core
                    min_4 = pl.min((core + 1) * groups_per_core, work)
                    for group in pl.range(mul_9, pl.max(min_4, mul_9), 1):
                        mul_11 = group * group_rows
                        min_5 = pl.min((group + 1) * group_rows, M)
                        for row_1 in pl.range(mul_11, pl.max(min_5, mul_11), 1):
                            for start_1 in pl.range(0, pl.max(N, 0), 256):
                                valid_1 = pl.min(256, N - start_1)
                                if slot == 0:
                                    add_23 = start_1 + valid_1
                                    pl.set_validshape(b_4, [valid_1, 4])
                                    pl.load(b_4, bboxes_gm, [start_1, 0])
                                    pl.set_validshape(b_4, [256, 8])
                                    pl.set_validshape(g_4, [1, 4])
                                    view_25_offset = (
                                        pl.const(0, pl.DT_INT64) + row_1
                                    ) * pl.const(4, pl.DT_INT64)
                                    view_25_ptr = pl.addptr(gtboxes, view_25_offset)
                                    view_25_cols = pl.const(4, pl.DT_INT64)
                                    view_25_compact = pl.make_tensor(
                                        view_25_ptr,
                                        [1, view_25_cols],
                                        [view_25_cols, pl.const(1, pl.DT_INT64)],
                                    )
                                    pl.load(g_4, view_25_compact, [0, 0])
                                    pl.set_validshape(g_4, [1, 8])
                                    if Mode == 0:
                                        iou_vf_f32_c_iou(
                                            b_4,
                                            g_4,
                                            o_4,
                                            valid_1,
                                            _ascr_k0,
                                            _ascr_k1,
                                            eps,
                                            delta,
                                        )
                                    else:
                                        iou_vf_f32_c_iof(
                                            b_4,
                                            g_4,
                                            o_4,
                                            valid_1,
                                            _ascr_k0,
                                            _ascr_k1,
                                            eps,
                                            delta,
                                        )
                                    sub_21 = add_23 - start_1
                                    pl.set_validshape(
                                        o_4, [1, pl.min(valid_1, pl.min(sub_21, 256))]
                                    )
                                    view_26_offset = (
                                        pl.const(0, pl.DT_INT64) + row_1
                                    ) * N + (
                                        pl.const(0, pl.DT_INT64) + start_1
                                    ) * pl.const(1, pl.DT_INT64)
                                    view_26_ptr = pl.addptr(overlap, view_26_offset)
                                    view_26_cols = pl.const(0, pl.DT_INT64) + pl.min(
                                        valid_1, pl.min(sub_21, 256)
                                    )
                                    view_26_compact = pl.make_tensor(
                                        view_26_ptr,
                                        [1, view_26_cols],
                                        [view_26_cols, pl.const(1, pl.DT_INT64)],
                                    )
                                    pl.store(view_26_compact, o_4, [0, 0])
                                    pl.set_validshape(o_4, [1, 256])
                                else:
                                    add_27 = start_1 + valid_1
                                    pl.set_validshape(b_5, [valid_1, 4])
                                    pl.load(b_5, bboxes_gm, [start_1, 0])
                                    pl.set_validshape(b_5, [256, 8])
                                    pl.set_validshape(g_5, [1, 4])
                                    view_31_offset = (
                                        pl.const(0, pl.DT_INT64) + row_1
                                    ) * pl.const(4, pl.DT_INT64)
                                    view_31_ptr = pl.addptr(gtboxes, view_31_offset)
                                    view_31_cols = pl.const(4, pl.DT_INT64)
                                    view_31_compact = pl.make_tensor(
                                        view_31_ptr,
                                        [1, view_31_cols],
                                        [view_31_cols, pl.const(1, pl.DT_INT64)],
                                    )
                                    pl.load(g_5, view_31_compact, [0, 0])
                                    pl.set_validshape(g_5, [1, 8])
                                    if Mode == 0:
                                        iou_vf_f32_c_iou(
                                            b_5,
                                            g_5,
                                            o_5,
                                            valid_1,
                                            _ascr_k0,
                                            _ascr_k1,
                                            eps,
                                            delta,
                                        )
                                    else:
                                        iou_vf_f32_c_iof(
                                            b_5,
                                            g_5,
                                            o_5,
                                            valid_1,
                                            _ascr_k0,
                                            _ascr_k1,
                                            eps,
                                            delta,
                                        )
                                    sub_25 = add_27 - start_1
                                    pl.set_validshape(
                                        o_5, [1, pl.min(valid_1, pl.min(sub_25, 256))]
                                    )
                                    view_32_offset = (
                                        pl.const(0, pl.DT_INT64) + row_1
                                    ) * N + (
                                        pl.const(0, pl.DT_INT64) + start_1
                                    ) * pl.const(1, pl.DT_INT64)
                                    view_32_ptr = pl.addptr(overlap, view_32_offset)
                                    view_32_cols = pl.const(0, pl.DT_INT64) + pl.min(
                                        valid_1, pl.min(sub_25, 256)
                                    )
                                    view_32_compact = pl.make_tensor(
                                        view_32_ptr,
                                        [1, view_32_cols],
                                        [view_32_cols, pl.const(1, pl.DT_INT64)],
                                    )
                                    pl.store(view_32_compact, o_5, [0, 0])
                                    pl.set_validshape(o_5, [1, 256])
                                slot = slot + 1 & 1
