# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# OPC loads this file by path; add its directory before importing _paths.
# ruff: noqa: E402

"""SyncResizeBilinearV2Grad kernel entry, host-shared tiling layout and path dispatch."""

import inspect as _inspect
import os as _os
import sys as _sys

_KERNEL_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _KERNEL_DIR not in _sys.path:
    _sys.path.insert(0, _KERNEL_DIR)

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.runtime.opc import pypto_compile as _pto_compile
from pypto_pro.runtime.tilingkey import TilingKeyField

from _paths.gather import _gather_path
from _paths.separable import (
    _separable_path,
    _separable_path_mc,
    _sparse_h_path_g,
)
from _paths.sparse_w import _sparse_hw_path
from _paths.sparse_xy import _sparse_h_path_x, _sparse_h_path_y
from _paths.sparse_zt import _sparse_h_path_t, _sparse_h_path_z


@dataclass
class SyncResizeBilinearV2GradTiling:
    lenN: int  # batch dim
    lenC: int  # channel dim
    lenSrcH: int  # H0, original_image / y height
    lenSrcW: int  # W0, original_image / y width
    lenDesH: int  # H1, grads height
    lenDesW: int  # W1, grads width
    # Exact power-of-two overflow guard factors (host computes them from the
    # covering-count bound nMax = hScan*wScan; see tiling.cpp).
    overflowInvScale: float  # 2^-overflowScaleExp
    overflowScale: float  # 2^+overflowScaleExp
    isNHWC: int  # 0 = NCHW layout, 1 = NHWC layout
    # Exact mapping: srcPos(i) = (numBase + i*numStep) / den; H has no crop offset.
    numBaseH: int  # numerator at i = 0, H axis
    numStepH: int  # numerator increment per grads row
    denH: int  # rational denominator, H axis
    numBaseW: int  # numerator at i = 0, W axis
    numStepW: int  # numerator increment per grads column
    denW: int  # rational denominator, W axis
    # --- separable-path row geometry (ignored by the gather path) ---
    rowElems: int  # y elements per row: W0 (NCHW) / W0*C (NHWC)
    rowsTotal: int  # y rows: N*C*H0 (NCHW) / N*H0 (NHWC)
    groupRows: int  # rows per group g; g*rowElems % 32 == 0
    wExt: int  # per-row grads extent: W1 (NCHW) / W1*C (NHWC)
    # --- multi-core separable fields (mcP == 0 selects the group-based path) ---
    mcP: int = 0  # H segments per row (>=1); 0 disables the multi-core path
    mcWPerSeg: int = 0  # w per W-segment; wPerSeg*lenC % 32 == 0 (NHWC) / 128 (NCHW)
    mcWSegs: int = 0  # W segments per row (>=1)
    # Host-selected specialization; spPath=7 reuses the gather compile variant.
    spPath: int = 0
    hLo: int = 0  # first H row with a nonzero tent (inclusive)
    hHi: int = 0  # last H row with a nonzero tent (inclusive)
    # Group path: zero all output blocks, synchronize, then update active rows.
    rowZeroFill: int = 0


# Compile variants: Deterministic=1 gather, Deterministic=2 separable/sparse.
class SyncResizeBilinearV2GradTilingKey:
    Deterministic = TilingKeyField(bits=1, values=[1, 2])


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
    tiling_key=SyncResizeBilinearV2GradTilingKey,
    datatype={"grads": "grads_dtype", "y": "y_dtype"},
    **_jit_arch_options,
)
def sync_resize_bilinear_v2_grad(
    grads: pl.Ptr[pl.DT_UINT8],
    original_image: pl.Ptr[pl.DT_UINT8],
    y: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: SyncResizeBilinearV2GradTiling,
):
    if Deterministic == 1:  # noqa: F821 (pypto tiling-key注)
        _gather_path(grads, y, tiling)
    elif tiling.spPath == 1:
        _sparse_h_path_x(grads, y, tiling)
    elif tiling.spPath == 2:
        _sparse_h_path_y(grads, y, tiling)
    elif tiling.spPath == 3:
        _sparse_h_path_g(grads, y, tiling)
    elif tiling.spPath == 4:
        _sparse_h_path_z(grads, y, tiling)
    elif tiling.spPath == 5:
        _sparse_h_path_t(grads, y, tiling)
    elif tiling.spPath == 6:
        _sparse_hw_path(grads, y, tiling)
    elif tiling.mcP > 0:
        _separable_path_mc(grads, workspace, y, tiling)
    else:
        _separable_path(grads, y, tiling)
