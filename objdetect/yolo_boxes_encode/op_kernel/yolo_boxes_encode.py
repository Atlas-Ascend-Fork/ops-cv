#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#

"""YoloBoxesEncode, single GEIR entry.

The VF arithmetic follows the frozen reference implementation; only the launch
envelope uses runtime N and tiling supplied by the CANN host.
"""
# PyPTO DSL injects the tiling-key Mode and dtype constants at codegen time;
# the unused mask handles are kept for DSL lifetime management.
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


class YoloBoxesEncodeKey:
    Mode = TilingKeyField(bits=1, values=[0, 1])


@dataclasses.dataclass
class YoloBoxesEncodeTiling:
    N: int
    groups_per_core: int


@pl.vector_function
def encode_rows_f32_hp(a, g, s, out, rows):
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pf = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    pw = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    pi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    cf = rows
    ch = rows
    cw = rows * 2
    ci = rows
    pf = vf.update_mask(cf, dtype=pl.DT_FP32)
    ph = vf.update_mask(ch, dtype=pl.DT_FP16)
    pw = vf.update_mask(cw, dtype=pl.DT_FP16)
    pi = vf.update_mask(ci, dtype=pl.DT_FP32)
    row = vf.arange(0, dtype=pl.DT_UINT32)
    base_raw = vf.muls(row, pl.const(8, pl.DT_UINT32), pu)
    izero = vf.full(0, dtype=pl.DT_UINT32)
    base = vf.select(base_raw, izero, pf)
    stride_int = vf.load_align(s, 0)
    stride_raw_f = vf.astype(
        stride_int,
        pi,
        dtype=pl.DT_FP32,
        round_mode=pl.VFRoundMode.CAST_ROUND,
        saturate=pl.SaturateMode.OFF,
    )
    stride_h = vf.astype(
        stride_raw_f,
        pf,
        dtype=pl.DT_FP16,
        round_mode=pl.VFRoundMode.CAST_ROUND,
        saturate=pl.SaturateMode.OFF,
    )
    stride_f = vf.astype(stride_h, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
    threshold = vf.full(1e-06, dtype=pl.DT_FP32)
    for axis in pl.range(0, 2, 1):
        i0 = vf.adds(base, axis, pu)
        i1 = vf.adds(i0, 2, pu)
        a0_native = vf.gather(a, i0, pf)
        a1_native = vf.gather(a, i1, pf)
        g0_native = vf.gather(g, i0, pf)
        g1_native = vf.gather(g, i1, pf)
        a0 = vf.move(a0_native, _pall_f32)
        a1 = vf.move(a1_native, _pall_f32)
        g0 = vf.move(g0_native, _pall_f32)
        g1 = vf.move(g1_native, _pall_f32)
        center_nan = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        ac_sum = vf.add(a0, a1, pf)
        ac = vf.muls(ac_sum, 0.5, pf)
        gc_sum = vf.add(g0, g1, pf)
        gc = vf.muls(gc_sum, 0.5, pf)
        center_diff = vf.sub(gc, ac, pf)
        center_q = vf.div(center_diff, stride_f, pf)
        center_raw = vf.adds(center_q, 0.5, pf)
        center_nan = vf.ne(center_raw, center_raw, pf)
        center_low = vf.maxs(center_raw, 1e-06, pf)
        center_clip = vf.mins(center_low, 0.999999, pf)
        center = vf.select(center_raw, center_clip, center_nan)
        small = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        ratio_nan = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        aw = vf.sub(a1, a0, pf)
        gw = vf.sub(g1, g0, pf)
        abs_aw = vf.abs(aw, pf)
        small = vf.lt(abs_aw, threshold, pf)
        scaled_aw = vf.muls(aw, 8.507059173023462e37, pf)
        scaled_gw = vf.muls(gw, 8.507059173023462e37, pf)
        safe_aw = vf.select(scaled_aw, aw, small)
        safe_gw = vf.select(scaled_gw, gw, small)
        ratio = vf.div(safe_gw, safe_aw, pf)
        ratio_nan = vf.ne(ratio, ratio, pf)
        ratio_low = vf.maxs(ratio, 1e-06, pf)
        ratio_clip = vf.mins(ratio_low, 65504.0, pf)
        ratio_final = vf.select(ratio, ratio_clip, ratio_nan)
        size = vf.ln(ratio_final, pf)
        vf.scatter(out, center, i0, pf)
        vf.scatter(out, size, i1, pf)


@pl.vector_function
def encode_rows_f32_perf(a, g, s, out, rows):
    _pall_f32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pf = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    pw = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    pi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    cf = rows
    ch = rows
    cw = rows * 2
    ci = rows
    pf = vf.update_mask(cf, dtype=pl.DT_FP32)
    ph = vf.update_mask(ch, dtype=pl.DT_FP16)
    pw = vf.update_mask(cw, dtype=pl.DT_FP16)
    pi = vf.update_mask(ci, dtype=pl.DT_FP32)
    row = vf.arange(0, dtype=pl.DT_UINT32)
    base_raw = vf.muls(row, pl.const(8, pl.DT_UINT32), pu)
    izero = vf.full(0, dtype=pl.DT_UINT32)
    base = vf.select(base_raw, izero, pf)
    stride_int = vf.load_align(s, 0)
    stride_raw_f = vf.astype(
        stride_int,
        pi,
        dtype=pl.DT_FP32,
        round_mode=pl.VFRoundMode.CAST_ROUND,
        saturate=pl.SaturateMode.OFF,
    )
    stride_h = vf.astype(
        stride_raw_f,
        pf,
        dtype=pl.DT_FP16,
        round_mode=pl.VFRoundMode.CAST_ROUND,
        saturate=pl.SaturateMode.OFF,
    )
    stride_f = vf.astype(stride_h, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
    threshold = vf.full(1e-06, dtype=pl.DT_FP32)
    for axis in pl.range(0, 2, 1):
        i0 = vf.adds(base, axis, pu)
        i1 = vf.adds(i0, 2, pu)
        a0_native = vf.gather(a, i0, pf)
        a1_native = vf.gather(a, i1, pf)
        g0_native = vf.gather(g, i0, pf)
        g1_native = vf.gather(g, i1, pf)
        a0 = vf.move(a0_native, _pall_f32)
        a1 = vf.move(a1_native, _pall_f32)
        g0 = vf.move(g0_native, _pall_f32)
        g1 = vf.move(g1_native, _pall_f32)
        a0h = vf.astype(
            a0,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        a1h = vf.astype(
            a1,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        g0h = vf.astype(
            g0,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        g1h = vf.astype(
            g1,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        a0 = vf.astype(a0h, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        a1 = vf.astype(a1h, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        g0 = vf.astype(g0h, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        g1 = vf.astype(g1h, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        center_nan = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        ac_sum = vf.add(a0, a1, pf)
        ac = vf.muls(ac_sum, 0.5, pf)
        gc_sum = vf.add(g0, g1, pf)
        gc = vf.muls(gc_sum, 0.5, pf)
        center_diff = vf.sub(gc, ac, pf)
        center_q = vf.div(center_diff, stride_f, pf)
        center_raw = vf.adds(center_q, 0.5, pf)
        center_nan = vf.ne(center_raw, center_raw, pf)
        center_low = vf.maxs(center_raw, 1e-06, pf)
        center_clip = vf.mins(center_low, 0.999999, pf)
        center = vf.select(center_raw, center_clip, center_nan)
        small = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        ratio_nan = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        aw = vf.sub(a1, a0, pf)
        gw = vf.sub(g1, g0, pf)
        abs_aw = vf.abs(aw, pf)
        small = vf.lt(abs_aw, threshold, pf)
        scaled_aw = vf.muls(aw, 8.507059173023462e37, pf)
        scaled_gw = vf.muls(gw, 8.507059173023462e37, pf)
        safe_aw = vf.select(scaled_aw, aw, small)
        safe_gw = vf.select(scaled_gw, gw, small)
        ratio = vf.div(safe_gw, safe_aw, pf)
        ratio_nan = vf.ne(ratio, ratio, pf)
        ratio_low = vf.maxs(ratio, 1e-06, pf)
        ratio_clip = vf.mins(ratio_low, 65504.0, pf)
        ratio_final = vf.select(ratio, ratio_clip, ratio_nan)
        size = vf.ln(ratio_final, pf)
        center_half = vf.astype(
            center,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        size_half = vf.astype(
            size,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        center = vf.astype(
            center_half, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        size = vf.astype(size_half, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        vf.scatter(out, center, i0, pf)
        vf.scatter(out, size, i1, pf)


@pl.vector_function
def encode_rows_f16_hp(a, g, s, out, rows):
    pf = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    pw = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    pi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    cf = rows
    ch = rows
    cw = rows * 2
    ci = rows
    pf = vf.update_mask(cf, dtype=pl.DT_FP32)
    ph = vf.update_mask(ch, dtype=pl.DT_FP16)
    pw = vf.update_mask(cw, dtype=pl.DT_FP16)
    pi = vf.update_mask(ci, dtype=pl.DT_FP32)
    row = vf.arange(0, dtype=pl.DT_UINT16)
    base_raw = vf.muls(row, pl.const(16, pl.DT_UINT16), pu)
    izero = vf.full(0, dtype=pl.DT_UINT16)
    base = vf.select(base_raw, izero, ph)
    stride_int = vf.load_align(s, 0)
    stride_raw_f = vf.astype(
        stride_int,
        pi,
        dtype=pl.DT_FP32,
        round_mode=pl.VFRoundMode.CAST_ROUND,
        saturate=pl.SaturateMode.OFF,
    )
    stride_h = vf.astype(
        stride_raw_f,
        pf,
        dtype=pl.DT_FP16,
        round_mode=pl.VFRoundMode.CAST_ROUND,
        saturate=pl.SaturateMode.OFF,
    )
    stride_f = vf.astype(stride_h, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
    threshold = vf.full(1e-06, dtype=pl.DT_FP32)
    for axis in pl.range(0, 2, 1):
        i0 = vf.adds(base, axis, pu)
        i1 = vf.adds(i0, 2, pu)
        a0_native = vf.gather(a, i0, ph)
        a1_native = vf.gather(a, i1, ph)
        g0_native = vf.gather(g, i0, ph)
        g1_native = vf.gather(g, i1, ph)
        a0_pair, a0_unused = vf.interleave(a0_native, a0_native)
        a1_pair, a1_unused = vf.interleave(a1_native, a1_native)
        g0_pair, g0_unused = vf.interleave(g0_native, g0_native)
        g1_pair, g1_unused = vf.interleave(g1_native, g1_native)
        a0 = vf.astype(a0_pair, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        a1 = vf.astype(a1_pair, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        g0 = vf.astype(g0_pair, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        g1 = vf.astype(g1_pair, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        center_nan = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        ac_sum = vf.add(a0, a1, pf)
        ac = vf.muls(ac_sum, 0.5, pf)
        gc_sum = vf.add(g0, g1, pf)
        gc = vf.muls(gc_sum, 0.5, pf)
        center_diff = vf.sub(gc, ac, pf)
        center_q = vf.div(center_diff, stride_f, pf)
        center_raw = vf.adds(center_q, 0.5, pf)
        center_nan = vf.ne(center_raw, center_raw, pf)
        center_low = vf.maxs(center_raw, 1e-06, pf)
        center_clip = vf.mins(center_low, 0.999999, pf)
        center = vf.select(center_raw, center_clip, center_nan)
        small = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        ratio_nan = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        aw = vf.sub(a1, a0, pf)
        gw = vf.sub(g1, g0, pf)
        abs_aw = vf.abs(aw, pf)
        small = vf.lt(abs_aw, threshold, pf)
        scaled_aw = vf.muls(aw, 8.507059173023462e37, pf)
        scaled_gw = vf.muls(gw, 8.507059173023462e37, pf)
        safe_aw = vf.select(scaled_aw, aw, small)
        safe_gw = vf.select(scaled_gw, gw, small)
        ratio = vf.div(safe_gw, safe_aw, pf)
        ratio_nan = vf.ne(ratio, ratio, pf)
        ratio_low = vf.maxs(ratio, 1e-06, pf)
        ratio_clip = vf.mins(ratio_low, 65504.0, pf)
        ratio_final = vf.select(ratio, ratio_clip, ratio_nan)
        size = vf.ln(ratio_final, pf)
        center_half_out = vf.astype(
            center,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        size_half_out = vf.astype(
            size,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        center_pack, center_unused = vf.de_interleave(center_half_out, center_half_out)
        size_pack, size_unused = vf.de_interleave(size_half_out, size_half_out)
        vf.scatter(out, center_pack, i0, ph)
        vf.scatter(out, size_pack, i1, ph)


@pl.vector_function
def encode_rows_f16_perf(a, g, s, out, rows):
    pf = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    ph = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    pw = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    pi = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    pu = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    cf = rows
    ch = rows
    cw = rows * 2
    ci = rows
    pf = vf.update_mask(cf, dtype=pl.DT_FP32)
    ph = vf.update_mask(ch, dtype=pl.DT_FP16)
    pw = vf.update_mask(cw, dtype=pl.DT_FP16)
    pi = vf.update_mask(ci, dtype=pl.DT_FP32)
    row = vf.arange(0, dtype=pl.DT_UINT16)
    base_raw = vf.muls(row, pl.const(16, pl.DT_UINT16), pu)
    izero = vf.full(0, dtype=pl.DT_UINT16)
    base = vf.select(base_raw, izero, ph)
    stride_int = vf.load_align(s, 0)
    stride_raw_f = vf.astype(
        stride_int,
        pi,
        dtype=pl.DT_FP32,
        round_mode=pl.VFRoundMode.CAST_ROUND,
        saturate=pl.SaturateMode.OFF,
    )
    stride_h = vf.astype(
        stride_raw_f,
        pf,
        dtype=pl.DT_FP16,
        round_mode=pl.VFRoundMode.CAST_ROUND,
        saturate=pl.SaturateMode.OFF,
    )
    stride_f = vf.astype(stride_h, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
    threshold = vf.full(1e-06, dtype=pl.DT_FP32)
    for axis in pl.range(0, 2, 1):
        i0 = vf.adds(base, axis, pu)
        i1 = vf.adds(i0, 2, pu)
        a0_native = vf.gather(a, i0, ph)
        a1_native = vf.gather(a, i1, ph)
        g0_native = vf.gather(g, i0, ph)
        g1_native = vf.gather(g, i1, ph)
        a0_pair, a0_unused = vf.interleave(a0_native, a0_native)
        a1_pair, a1_unused = vf.interleave(a1_native, a1_native)
        g0_pair, g0_unused = vf.interleave(g0_native, g0_native)
        g1_pair, g1_unused = vf.interleave(g1_native, g1_native)
        a0 = vf.astype(a0_pair, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        a1 = vf.astype(a1_pair, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        g0 = vf.astype(g0_pair, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        g1 = vf.astype(g1_pair, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        center_nan = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        ac_sum = vf.add(a0, a1, pf)
        ac = vf.muls(ac_sum, 0.5, pf)
        gc_sum = vf.add(g0, g1, pf)
        gc = vf.muls(gc_sum, 0.5, pf)
        center_diff = vf.sub(gc, ac, pf)
        center_q = vf.div(center_diff, stride_f, pf)
        center_raw = vf.adds(center_q, 0.5, pf)
        center_nan = vf.ne(center_raw, center_raw, pf)
        center_low = vf.maxs(center_raw, 1e-06, pf)
        center_clip = vf.mins(center_low, 0.999999, pf)
        center = vf.select(center_raw, center_clip, center_nan)
        small = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        ratio_nan = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
        aw = vf.sub(a1, a0, pf)
        gw = vf.sub(g1, g0, pf)
        abs_aw = vf.abs(aw, pf)
        small = vf.lt(abs_aw, threshold, pf)
        scaled_aw = vf.muls(aw, 8.507059173023462e37, pf)
        scaled_gw = vf.muls(gw, 8.507059173023462e37, pf)
        safe_aw = vf.select(scaled_aw, aw, small)
        safe_gw = vf.select(scaled_gw, gw, small)
        ratio = vf.div(safe_gw, safe_aw, pf)
        ratio_nan = vf.ne(ratio, ratio, pf)
        ratio_low = vf.maxs(ratio, 1e-06, pf)
        ratio_clip = vf.mins(ratio_low, 65504.0, pf)
        ratio_final = vf.select(ratio, ratio_clip, ratio_nan)
        size = vf.ln(ratio_final, pf)
        center_half = vf.astype(
            center,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        size_half = vf.astype(
            size,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        center = vf.astype(
            center_half, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF
        )
        size = vf.astype(size_half, pw, dtype=pl.DT_FP32, saturate=pl.SaturateMode.OFF)
        center_half_out = vf.astype(
            center,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        size_half_out = vf.astype(
            size,
            pf,
            dtype=pl.DT_FP16,
            round_mode=pl.VFRoundMode.CAST_ROUND,
            saturate=pl.SaturateMode.OFF,
        )
        center_pack, center_unused = vf.de_interleave(center_half_out, center_half_out)
        size_pack, size_unused = vf.de_interleave(size_half_out, size_half_out)
        vf.scatter(out, center_pack, i0, ph)
        vf.scatter(out, size_pack, i1, ph)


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
    tiling_key=YoloBoxesEncodeKey,
    datatype={
        "anchor_boxes": "box_dtype",
        "gt_bboxes": "box_dtype",
        "encoded_bboxes": "box_dtype",
    },
    **_jit_arch_options,
)
def yolo_boxes_encode(
    anchor_boxes: pl.Ptr[pl.DT_UINT8],
    gt_bboxes: pl.Ptr[pl.DT_UINT8],
    stride: pl.Ptr[pl.DT_UINT8],
    encoded_bboxes: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: YoloBoxesEncodeTiling,
):
    N = tiling.N
    groups_per_core = tiling.groups_per_core
    anchor_ptr = pl.make_ptr(anchor_boxes, box_dtype)
    gt_ptr = pl.make_ptr(gt_bboxes, box_dtype)
    stride_ptr = pl.make_ptr(stride, pl.DT_INT32)
    output_ptr = pl.make_ptr(encoded_bboxes, box_dtype)
    anchors = pl.make_tensor(
        anchor_ptr, [N, 4], [pl.const(4, pl.DT_INT64), pl.const(1, pl.DT_INT64)]
    )
    targets = pl.make_tensor(
        gt_ptr, [N, 4], [pl.const(4, pl.DT_INT64), pl.const(1, pl.DT_INT64)]
    )
    scales = pl.make_tensor(stride_ptr, [1, N], [N, pl.const(1, pl.DT_INT64)])
    result = pl.make_tensor(
        output_ptr, [N, 4], [pl.const(4, pl.DT_INT64), pl.const(1, pl.DT_INT64)]
    )
    if box_dtype == pl.DT_FP16:
        with pl.section_vector():
            a_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[0, 2048],
                mutex_ids=[0, 1],
                depth=2,
            )
            g_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[4096, 6144],
                mutex_ids=[2, 3],
                depth=2,
            )
            o_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[64, 16], dtype=pl.DT_FP16, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[8192, 10240],
                mutex_ids=[4, 5],
                depth=2,
            )
            s_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[12288, 12544],
                mutex_ids=[6, 7],
                depth=2,
            )
            core = pl.astype(pl.get_block_idx(), pl.DT_INT64)
            for task in pl.range(
                core * groups_per_core,
                pl.min((core + 1) * groups_per_core, (N + 63) // 64),
                1,
            ):
                start = task * 64
                rows = pl.min(64, N - start)
                slot = task & 1
                a = a_group[slot]
                g = g_group[slot]
                o = o_group[slot]
                s = s_group[slot]
                pl.set_validshape(a, [rows, 4])
                pl.load(a, anchors, [start, 0])
                pl.set_validshape(a, [64, 16])
                pl.set_validshape(g, [rows, 4])
                pl.load(g, targets, [start, 0])
                pl.set_validshape(g, [64, 16])
                pl.set_validshape(s, [1, rows])
                pl.load(s, scales, [0, start])
                pl.set_validshape(s, [1, 64])
                if Mode == 0:
                    encode_rows_f16_hp(a, g, s, o, rows)
                else:
                    encode_rows_f16_perf(a, g, s, o, rows)
                pl.set_validshape(o, [rows, 4])
                pl.store(result, o, [start, 0])
                pl.set_validshape(o, [64, 16])
    else:
        with pl.section_vector():
            a_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[64, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[0, 2048],
                mutex_ids=[0, 1],
                depth=2,
            )
            g_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[64, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[4096, 6144],
                mutex_ids=[2, 3],
                depth=2,
            )
            o_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[64, 8], dtype=pl.DT_FP32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[8192, 10240],
                mutex_ids=[4, 5],
                depth=2,
            )
            s_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[1, 64], dtype=pl.DT_INT32, target_memory=pl.MemorySpace.Vec
                ),
                addrs=[12288, 12544],
                mutex_ids=[6, 7],
                depth=2,
            )
            core = pl.astype(pl.get_block_idx(), pl.DT_INT64)
            for task in pl.range(
                core * groups_per_core,
                pl.min((core + 1) * groups_per_core, (N + 63) // 64),
                1,
            ):
                start = task * 64
                rows = pl.min(64, N - start)
                slot = task & 1
                a = a_group[slot]
                g = g_group[slot]
                o = o_group[slot]
                s = s_group[slot]
                pl.set_validshape(a, [rows, 4])
                pl.load(a, anchors, [start, 0])
                pl.set_validshape(a, [64, 8])
                pl.set_validshape(g, [rows, 4])
                pl.load(g, targets, [start, 0])
                pl.set_validshape(g, [64, 8])
                pl.set_validshape(s, [1, rows])
                pl.load(s, scales, [0, start])
                pl.set_validshape(s, [1, 64])
                if Mode == 0:
                    encode_rows_f32_hp(a, g, s, o, rows)
                else:
                    encode_rows_f32_perf(a, g, s, o, rows)
                pl.set_validshape(o, [rows, 4])
                pl.store(result, o, [start, 0])
                pl.set_validshape(o, [64, 8])
