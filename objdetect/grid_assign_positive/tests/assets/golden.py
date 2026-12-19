#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TTK TestSpec golden for GridAssignPositive (operator directory / package ``grid_assign_positive``).

Reference math
--------------
The source of truth is ``spec/spec.yaml`` only: ``math_semantics.formula`` (Step 3 threshold
assignment + Step 4 GT fallback, ``gt_max_assign_all`` selecting mode_1 / mode_0),
``numerical_stability`` and the ``math_semantics.invariants``. Nothing under ``op/`` (kernel,
tiling, aclnn library, package) is imported or reused.

Implementation path (backend priority T1 > T2 > T3): **T2 - PyTorch basic-operator composition**.
* T1 (a single equivalent PyTorch API) is skipped: no such API exists. ``spec.yaml``
  ``math_semantics.reference_oracle`` is ``absent: true`` (PyTorch aten has no GridAssignPositive).
  The semantic baseline, mmdetection ``GridAssigner.assign``, is a Python class with a different
  interface (it computes the IoU matrix itself, has no ``num_gts`` and uses a non-zero test for
  mode_0), so it is not a callable single-API oracle either.
* T2 is chosen because the complete formula is expressed with PyTorch basic tensor operators:
  ``Tensor.to`` (cast), ``Tensor.__gt__`` / ``Tensor.__eq__`` / ``Tensor.__ne__`` (mask compares),
  ``&`` (mask AND), ``torch.where`` (masked select), ``Tensor.unsqueeze``,
  ``Tensor.max(dim=0)`` (integer max-select of GT indices), ``torch.arange`` and ``torch.tensor``
  (threshold materialised in the main dtype).
* T3 (NumPy) is not needed: T2 applies. The Kernel / GEIR routes hand the golden NumPy arrays; they
  are wrapped with ``torch.from_numpy`` and computed with the same torch code.

Numerical rules (``spec.yaml`` ``numerical_stability`` / ``determinism``)
-----------------------------------------------------------------------
* ``compare_in_input_dtype_domain``: every comparison runs in the main-dtype domain D (float16 or
  float32, the dtype of ``assigned_gt_inds``). The thresholds ``pos_iou_thr`` / ``min_pos_iou`` are
  materialised in D first (round-to-nearest-even) and compared with strict ``>``, which is what the
  operator does (threshold broadcast in D, then compare).
* ``equality_compare_same_source``: ``overlaps == gt_max_overlaps`` compares the two operands exactly
  as they are passed in; the golden never recomputes ``gt_max_overlaps``.
* Float64 accumulation rule: not applicable. The operator has no floating-point accumulation at all
  (``determinism.accumulation_order = none``); the only reduction is an exact int64 max-select of the
  GT indices ``j + 1``. Promoting values to float64 before comparing would change the semantics, so
  the golden never promotes.
* TTK ``golden_mode == "Promote"`` (reached only through a CLI ``--compare cross_check|mixed``
  override): the framework has then already lifted the inputs one level (float16 -> float32,
  float32 -> float64). The golden maps them back to D and keeps comparing in D. With the declared
  ``binary_equal`` standard TTK never promotes, so the inputs arrive in their native dtype.

Caller-input isolation
----------------------
The operator is not in-place (``outputs.aliasing: none``). Inputs are treated as read-only: every
step builds new tensors (``to`` / comparisons / ``torch.where``); nothing is written in place and no
input storage is modified, neither for float64 inputs nor for storage-sharing views.

Registration (``__spec__``) -- a key only changes lookup, never the golden math
------------------------------------------------------------------------------
* ``grid_assign_positive``: ``opInterface.value`` of the installed ops-info file
  (``dev-package/vendors/GridAssignPositive/op_impl/ai_core/tbe/config/ascend950/
  aic-ascend950-ops-info.json``). It is identical to ``spec.yaml`` ``op.name``. TTK looks Kernel and
  GEIR specs up by this key (CSV ``op_name``).
* ``aclnnGridAssignPositive``: ``aclnn`` + PascalCase operator name (ACLNN CSV ``api_name``).
* ``GridAssignPositive``: the GE op type, registered as an alias following the ops-cv
  ``tests/assets`` convention.

Tolerance
---------
``binary_equal`` for float16 and float32, taken from ``spec.yaml``
``math_semantics.numerical_tolerance.per_dtype`` (metric ``bitwise_equal``, rtol = atol = 0): the
output carries integer-valued GT indices, so any difference is an error. No cross_check override is
applied: this spec has no top-level ``cross_check`` block, and with ``reference_oracle.absent = true``
there is no competitor API to cross-check against.

``third_party``
---------------
No competitor API exists (see T1 above), so no external framework API is declared. The ``torch``
entry is a *vendor implementation* in TTK's class form (small-operator composition): the same torch
code as the golden, executed by the XPU server in a separate process. It exists so that an explicit
``--compare cross_check`` or ``--xpu-perf`` run has a third party to execute; it is not an
independent oracle. Its ``__call__`` parameters are named exactly like the operator inputs and
attributes (``pos_iou_thr``, ``min_pos_iou``, ``gt_max_assign_all``) because the XPU server binds
them by name; the camelCase spellings are accepted as keyword aliases, and a missing attribute
raises instead of silently running with a default.
"""

__spec__ = {
    "grid_assign_positive": "GridAssignPositiveTestSpec",
    "aclnnGridAssignPositive": "GridAssignPositiveTestSpec",
    "GridAssignPositive": "GridAssignPositiveTestSpec",
}

import numpy as np
import torch

# Inverse of TTK's golden promotion (DTYPE_PROMOTE_MAP) for the main dtypes of this operator.
_PROMOTED_TO_DECLARED = {"float32": "float16", "float64": "float32"}

_TRUE_STRINGS = {"true", "1", "yes", "y"}
_FALSE_STRINGS = {"false", "0", "no", "n"}


def _to_torch(value):
    """numpy.ndarray -> torch.Tensor sharing memory (read-only use); torch.Tensor passes through."""
    if isinstance(value, torch.Tensor):
        return value
    array = np.ascontiguousarray(value)
    if not array.flags.writeable:
        array = array.copy()  # torch rejects non-writable numpy memory
    return torch.from_numpy(array)


def _dtype_name(tensor):
    """'float16' for torch.float16 and numpy float16 alike."""
    return str(tensor.dtype).replace("torch.", "")


def _scalar_int(value):
    """num_gts[0] as a Python int (tensor, ndarray or scalar)."""
    if isinstance(value, torch.Tensor):
        return int(value.reshape(-1)[0].item())
    if isinstance(value, np.ndarray):
        return int(np.asarray(value).reshape(-1)[0])
    return int(value)


def _as_bool(value):
    """gt_max_assign_all as a Python bool (bool / int / float / 'true' / 'false')."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_STRINGS:
            return True
        if text in _FALSE_STRINGS:
            return False
        raise ValueError(
            f"GridAssignPositive: cannot interpret gt_max_assign_all={value!r} as bool"
        )
    if isinstance(value, torch.Tensor):
        return bool(value.reshape(-1)[0].item())
    if isinstance(value, np.ndarray):
        return bool(np.asarray(value).reshape(-1)[0])
    return bool(value)


def _required_attribute(name, value, alias_value):
    """Operator-named value, else the camelCase alias; a missing required attribute is an error."""
    if value is None:
        value = alias_value
    if value is None:
        raise ValueError(
            f"GridAssignPositive: required attribute '{name}' was not provided"
        )
    return value


def _comparison_domain(assigned_gt_inds, golden_mode=None):
    """Main dtype D as a string.

    ``golden_mode == "Promote"`` means TTK already lifted the inputs one level (float16 -> float32,
    float32 -> float64); the declared dtype is restored so that the comparison domain stays D.
    """
    name = _dtype_name(assigned_gt_inds)
    if golden_mode == "Promote":
        return _PROMOTED_TO_DECLARED.get(name, name)
    return name


def _compute(
    assigned_gt_inds,
    overlaps,
    box_responsible_flags,
    max_overlaps,
    argmax_overlaps,
    gt_max_overlaps,
    gt_argmax_overlaps,
    num_gts,
    pos_iou_thr,
    min_pos_iou,
    gt_max_assign_all,
    domain,
):
    """``spec.yaml`` ``math_semantics.formula`` on torch tensors. Never writes to an input.

    Symbols follow the formula: a=assigned_gt_inds (n,), O=overlaps (k,n), phi=box_responsible_flags
    (n,), M=max_overlaps (n,), A=argmax_overlaps (n,), G=gt_max_overlaps (k,), P=gt_argmax_overlaps
    (k,), g=num_gts[0], t_p=pos_iou_thr, t_m=min_pos_iou, gamma=gt_max_assign_all, D=domain.
    """
    dtype = getattr(torch, domain)  # D: comparison domain and output dtype
    device = overlaps.device

    a = assigned_gt_inds.to(dtype)
    ov = overlaps.to(dtype)
    M = max_overlaps.to(dtype)
    G = gt_max_overlaps.to(dtype)
    k, n = ov.shape

    j_seq = torch.arange(k, device=device)  # GT index j = 0..k-1 (ascending)
    n_seq = torch.arange(n, device=device)  # anchor index
    k_eff = min(_scalar_int(num_gts), k)  # k_eff = min(g, k)

    thr_p = torch.tensor(float(pos_iou_thr), dtype=dtype, device=device)  # t_p in D
    thr_m = torch.tensor(float(min_pos_iou), dtype=dtype, device=device)  # t_m in D

    f = box_responsible_flags != 0  # (n,)  (1) f[n] = 1[phi[n] != 0]
    v = (G > thr_m) & (j_seq < k_eff)  # (k,)  v[j] = 1[G[j] > t_m], only j < k_eff

    # ---- Step 3 threshold assignment ----
    h = M > thr_p  # (n,)  (2) h[n] = 1[M[n] > t_p], strict
    pos = h & f  # (n,)  p[n] = h[n] * f[n]
    b = argmax_overlaps.to(dtype) + 1  # (n,)  (3) b[n] = cast_D(A[n]) + 1
    y0 = torch.where(pos, b, a)  # (n,)  (4) y0[n] = pos[n] ? b[n] : a[n]

    # ---- Step 4 GT fallback: j ascending, a later write overwrites an earlier one ----
    # mode_1 (5): e[n] = 1[O[j,n] = G[j]], e'[n] = e[n] * f[n]
    # mode_0 (6): anchor P[j], written only when phi[P[j]] == 1
    if gt_max_assign_all:
        hit = (ov == G.unsqueeze(1)) & f.unsqueeze(0) & v.unsqueeze(1)  # (k,n)
    else:
        hit = gt_argmax_overlaps.unsqueeze(1) == n_seq.unsqueeze(0)  # (k,n)
        hit = hit & (box_responsible_flags == 1).unsqueeze(0) & v.unsqueeze(1)  # (k,n)
    # Writing j+1 for ascending j equals "the largest hit j+1 per anchor".
    zeros = torch.zeros((1, 1), dtype=j_seq.dtype, device=device)
    last = (
        torch.where(hit, (j_seq + 1).unsqueeze(1), zeros).max(dim=0).values
    )  # (n,) int64, exact
    return torch.where(last > 0, last.to(dtype), y0)  # (n,) dtype D


class GridAssignPositiveTestSpec:
    """GridAssignPositive test spec: golden (Kernel / GEIR numpy, ACLNN torch) + tolerance + vendor."""

    tolerance = {
        "float16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
    }

    def golden(
        assigned_gt_inds,
        overlaps,
        box_responsible_flags,
        max_overlaps,
        argmax_overlaps,
        gt_max_overlaps,
        gt_argmax_overlaps,
        num_gts,
        pos_iou_thr=None,
        min_pos_iou=None,
        gt_max_assign_all=None,
        *,
        posIouThr=None,
        minPosIou=None,
        gtMaxAssignAll=None,
        **kwargs,
    ):
        """Reference output ``assigned_gt_inds_pos`` (n,), dtype D.

        Inputs follow the operator definition order (Kernel / GEIR: numpy.ndarray; ACLNN: CPU
        torch.Tensor). The three required attributes arrive positionally (ACLNN C-header order) or by
        keyword under the operator / GE names (``pos_iou_thr``, ``min_pos_iou``,
        ``gt_max_assign_all``) or their ACLNN camelCase spellings; no route-specific wrapper is
        needed. ``**kwargs`` absorbs TTK meta information (``input_dtypes``, ``golden_mode``, ...).
        Returns ``[numpy.ndarray]`` for numpy inputs and ``[torch.Tensor]`` for torch inputs.
        """
        tensors = tuple(
            _to_torch(value)
            for value in (
                assigned_gt_inds,
                overlaps,
                box_responsible_flags,
                max_overlaps,
                argmax_overlaps,
                gt_max_overlaps,
                gt_argmax_overlaps,
                num_gts,
            )
        )
        domain = _comparison_domain(tensors[0], kwargs.get("golden_mode"))
        out = _compute(
            *tensors,
            _required_attribute("pos_iou_thr", pos_iou_thr, posIouThr),
            _required_attribute("min_pos_iou", min_pos_iou, minPosIou),
            _as_bool(
                _required_attribute(
                    "gt_max_assign_all", gt_max_assign_all, gtMaxAssignAll
                )
            ),
            domain,
        )
        if isinstance(assigned_gt_inds, torch.Tensor):
            return [out]
        return [out.numpy()]

    class TorchVendor:
        """``third_party = {"torch": TorchVendor}``: the golden math run on the XPU server.

        The XPU server binds parameters BY NAME: the names below are the operator input and
        attribute names verbatim, and the camelCase attribute spellings are accepted as keyword
        aliases. A missing attribute raises (the request fails) instead of silently using a default.
        """

        def __call__(
            self,
            assigned_gt_inds,
            overlaps,
            box_responsible_flags,
            max_overlaps,
            argmax_overlaps,
            gt_max_overlaps,
            gt_argmax_overlaps,
            num_gts,
            pos_iou_thr=None,
            min_pos_iou=None,
            gt_max_assign_all=None,
            *,
            posIouThr=None,
            minPosIou=None,
            gtMaxAssignAll=None,
            **kwargs,
        ):
            tensors = tuple(
                _to_torch(value)
                for value in (
                    assigned_gt_inds,
                    overlaps,
                    box_responsible_flags,
                    max_overlaps,
                    argmax_overlaps,
                    gt_max_overlaps,
                    gt_argmax_overlaps,
                    num_gts,
                )
            )
            out = _compute(
                *tensors,
                _required_attribute("pos_iou_thr", pos_iou_thr, posIouThr),
                _required_attribute("min_pos_iou", min_pos_iou, minPosIou),
                _as_bool(
                    _required_attribute(
                        "gt_max_assign_all", gt_max_assign_all, gtMaxAssignAll
                    )
                ),
                _dtype_name(tensors[0]),
            )
            return [out]

    third_party = {"torch": TorchVendor}
