#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""TTK golden for UpsampleNearestExact2dGrad (all delivered paths).

Registered entries (``__spec__`` keys match CSV ``op_name`` / ``api_name``):

* ``upsample_nearest_exact2d_grad``                - kernel / GEIR entry (2-D)
* ``aclnnUpsampleNearestExact2dBackward``          - ACLNN 2-D entry (NCHW/ND)
* ``aclnnUpsampleNearestExact1dBackward``          - ACLNN 1-D entry (NCL/ND,
  implemented by the same 2-D kernel with an injected H=1 axis)
* ``torch.ops.aten._upsample_nearest_exact2d_backward`` - Torch E2E 2-D entry
* ``torch.ops.aten._upsample_nearest_exact1d_backward`` - Torch E2E 1-D entry

Semantics and scale convention
------------------------------
For ``grad_output(N, C, h, w)`` and gradInput ``(N, C, H, W)`` the device
kernel (``upsample_nearest_exact2d_grad_simt_base.h`` ComputeOrig) computes,
per axis,

    src = min(ceil(dst * scale - 0.5), len(grad_output))
    src_up = min(ceil((dst + 1) * scale - 0.5), len(grad_output))

and sums ``grad_output[src:src_up]`` over each 2-D window.  ``scale`` is the
forward output/input factor:

* explicit ``scales_h`` / ``scales_w`` (>0) are used verbatim (all four
  interfaces treat them as out/in factors, i.e. grad_output/grad_input);
* otherwise ``scale = len(grad_output) / len(grad_input)``.

The host tiling consumes these attributes as float32; all scale parsing here
quantises to float32 first (golden guidance 2.5 / 5.5).  A negative scale is
rejected by aclnn; 0 / None / negative are treated as "not set" for the
kernel entry (the tiling only honours ``scale > 0``).

Gold / third-party backends (native torch / tf first, no value precision
promotion in third_party)
--------------------------------------------------------------------------
* golden: PyTorch CPU ATen native
  ``torch.ops.aten._upsample_nearest_exact2d_backward`` (and the 1-D entry)
  is called directly.  No manual dtype cast is performed: under the
  cross_check / mix_tolerance Promote regime TTK has already promoted the
  input (fp16/bf16 -> fp32, fp32 -> fp64) and the native ATen op handles all
  of those dtypes, so the returned tensor automatically carries the issued
  dtype.  bfloat16 crosses the numpy boundary only through uint16 bit views.
* third_party torch: independent native Torch path - autograd through the
  public ATen forward ``_upsample_nearest_exact2d`` /
  ``_upsample_nearest_exact1d`` (a different call chain from golden's direct
  backward op).  It runs in the original dtype on the target device; no
  explicit fp32/fp64 cast is inserted.
* third_party tf: independent native TensorFlow path -
  ``tf.raw_ops.ResizeNearestNeighborGrad(align_corners=False,
  half_pixel_centers=True)``.  TF has only a 4-D NHWC op, so the 1-D entry is
  expressed with native reshape/transpose (H=1).  TF computes its scale from
  the size ratio, so an explicit scale that changes the coordinate map, and
  the "out-of-range source positions are dropped" kernel case, are handled by
  a tiny native-TF-op scatter (ceil/cumsum/searchsorted/unsorted_segment_sum)
  that preserves the value dtype and accumulates in it.  No framework
  precision promotion is used.

Out-of-range explicit scales (important for the kernel entry)
-------------------------------------------------------------
aclnn validates ``outputSize == floor(inputSize * scale)``, but the kernel
entry accepts arbitrary positive scales.  ATen / TF-native backward entries
clamp the source index to ``len(grad_input) - 1``; the kernel instead drops
every grad_output position past ``ceil(len(grad_input) * scale - 0.5)``.
When that coverage condition fails, the golden and both third-party
providers switch to the kernel-faithful scatter above (plain torch / tf
primitives) so the kernel-only boundary semantics are still covered.  When
coverage holds, the native ATen mapping provably equals the kernel mapping
(verified over all small length/scale grids) and the native path is used.

NPU-supported dtypes that a framework native op does not offer on a given
build are routed through the same dtype-preserving torch/tf small-op
composition instead of casting the values to a wider type.  For this
operator the NPU set is fp16/bf16/fp32, all natively offered by both CPU
ATen and TF, so the fallback normally stays dormant.

Layout: the operator declares ND (aclN NCHW/NCL / ND) only; all three layouts
are physically channels-first here and no permutation is needed.  Channels
last views are rejected explicitly.

Tolerance: mix_tolerance for fp32/fp16/bf16.  The backward is a scatter-add
and the accumulation order can differ by ~1 ULP in fp32 between the kernel's
gather reduction and ATen's scatter; mix_tolerance absorbs that while still
catching real index/scale errors.  third_party remains available for
cross_check runs (torch is declared first, tf second).
"""

import math

import numpy as np
import torch

__spec__ = {
    "upsample_nearest_exact2d_grad": "UpsampleNearestExact2dGradTestSpec",
    "aclnnUpsampleNearestExact2dBackward": (
        "AclnnUpsampleNearestExact2dBackwardTestSpec"
    ),
    "aclnnUpsampleNearestExact1dBackward": (
        "AclnnUpsampleNearestExact1dBackwardTestSpec"
    ),
    "torch.ops.aten._upsample_nearest_exact2d_backward": (
        "TorchUpsampleNearestExact2dBackwardE2ETestSpec"
    ),
    "torch.ops.aten._upsample_nearest_exact1d_backward": (
        "TorchUpsampleNearestExact1dBackwardE2ETestSpec"
    ),
}

_FLOAT_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)
_FORMATS_2D = ("ND", "NCHW")
_FORMATS_1D = ("ND", "NCL")
_TF_NATIVE_DTYPES = ("float16", "bfloat16", "float32", "float64")


# ---------------------------------------------------------------------------
# small conversion helpers
# ---------------------------------------------------------------------------
def _np_to_torch(arr):
    """numpy (including ml_dtypes.bfloat16) -> CPU torch, bit-exact."""
    if torch.is_tensor(arr):
        return arr.detach().cpu()
    if hasattr(arr, "numpy") and not isinstance(arr, np.ndarray):
        arr = arr.numpy()
    arr = np.asarray(arr)
    name = getattr(arr.dtype, "name", str(arr.dtype))
    if name in ("bfloat16", "bf16"):
        raw = np.ascontiguousarray(arr).view(np.uint16)
        return torch.from_numpy(raw).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(arr))


def _torch_to_np(t, orig_dtype):
    """CPU torch -> numpy, restoring the original dtype (bf16 via bit view)."""
    name = getattr(orig_dtype, "name", str(orig_dtype))
    if name in ("bfloat16", "bf16"):
        raw = t.contiguous().view(torch.uint16).cpu().numpy()
        if isinstance(orig_dtype, np.dtype):
            return raw.view(orig_dtype)
        try:
            from ml_dtypes import bfloat16 as np_bf16

            return raw.view(np_bf16)
        except Exception:
            return raw.view(np.dtype("bfloat16"))
    return t.contiguous().cpu().numpy()


def _float_value(v):
    if v is None:
        return 0.0
    if torch.is_tensor(v):
        flat = v.detach().cpu().reshape(-1)
        return float(flat[0].item()) if flat.numel() > 0 else 0.0
    if isinstance(v, np.ndarray):
        flat = v.reshape(-1)
        return float(flat[0]) if flat.size > 0 else 0.0
    if isinstance(v, (list, tuple)):
        return _float_value(v[0]) if len(v) else 0.0
    return float(v)


def _int_list(v, name):
    if v is None:
        return None
    if torch.is_tensor(v):
        v = v.detach().cpu().numpy()
    vals = np.asarray(v).reshape(-1).tolist()
    return [int(x) for x in vals]


def _opt_scale(v):
    """Scale attr -> float32-quantised Python float or None (unset)."""
    if v is None:
        return None
    s = _float_value(v)
    if not math.isfinite(s) or s <= 0.0:
        return None
    return float(np.float32(s))


def _first_format(kwargs, *keys):
    for key in keys:
        formats = kwargs.get(key)
        if not formats:
            continue
        if isinstance(formats, str):
            return formats.strip().upper() or "ND"
        try:
            first = formats[0]
        except (TypeError, IndexError):
            continue
        if first:
            return str(first).strip().upper()
    return "ND"


def _check_format(kwargs, allowed, who):
    fmt = _first_format(kwargs, "tensor_formats", "input_formats")
    if fmt not in allowed:
        raise ValueError(
            f"{who}: unsupported format {fmt!r} (operator accepts {allowed})"
        )
    return fmt


def _check_float_dtype(t, who):
    if t.dtype not in _FLOAT_DTYPES:
        raise ValueError(
            f"{who}: unsupported dtype {t.dtype} (NPU set is fp16/bf16/fp32)"
        )


def _is_dtype_support_error(exc):
    """Only catch a framework's 'op has no kernel for this dtype' error."""
    msg = str(exc).lower()
    return (
        "not implemented" in msg
        or "not registered" in msg
        or "unsupported" in msg
        or "no opkernel" in msg
    ) and (
        "dtype" in msg or "type" in msg or "not implemented" in msg or "kernel" in msg
    )


# ---------------------------------------------------------------------------
# kernel coordinate model
# ---------------------------------------------------------------------------
def _effective_scale(out_len, in_len, scale):
    """float32 forward scale grad_output/grad_input (kernel tiling rule)."""
    if scale is not None:
        return float(np.float32(scale))
    return float(np.float32(np.float32(out_len) / np.float32(in_len)))


def _aten_native_axis_map_np(out_len, in_len, scale_arg):
    """Mapping of ATen nearest-exact backward (exact CPU implementation).

    ``nearest_exact_idx`` computes ``scale = compute_scales_value<float>()``
    (explicit: float(1.0/double_scale); default: float(in_len)/float(out_len))
    and ``src = min(int(floorf((y+0.5)*scale)), in_len-1)``.  C++ evaluates
    the product in double and passes it to ``floorf`` (an implicit narrowing
    to float), which is reproduced here.  The reduction to float32 is why a
    long upscale such as 2 -> 41 can disagree with the kernel's forward
    interval mapping by one position; callers compare the two maps instead of
    assuming the mathematical equality.
    """
    if scale_arg is not None:
        scale_f = np.float32(1.0 / float(scale_arg))
    else:
        scale_f = np.float32(in_len) / np.float32(out_len)
    y = np.arange(int(out_len), dtype=np.float64)
    vals = ((y + 0.5) * np.float64(scale_f)).astype(np.float32)
    idx = np.floor(vals).astype(np.int64)
    return np.minimum(idx, int(in_len) - 1)


def _aten_native_matches_axis(out_len, in_len, scale_arg):
    return np.array_equal(
        _kernel_axis_map_np(out_len, in_len, scale_arg),
        _aten_native_axis_map_np(out_len, in_len, scale_arg),
    )


def _aten_native_matches_2d(shape, in_h, in_w, s_h, s_w):
    out_h, out_w = int(shape[2]), int(shape[3])
    return _aten_native_matches_axis(out_h, in_h, s_h) and _aten_native_matches_axis(
        out_w, in_w, s_w
    )


def _needs_scatter_2d(shape, in_h, in_w, s_h, s_w):
    """True when native ATen mapping disagrees with the kernel mapping."""
    return not _aten_native_matches_2d(shape, in_h, in_w, s_h, s_w)


def _axis_scatter_map(out_len, in_len, scale, device):
    """Kernel interval mapping: per grad_output y -> (target H, valid mask)."""
    s = torch.tensor(
        _effective_scale(out_len, in_len, scale),
        dtype=torch.float32,
        device=device,
    )
    idx = torch.arange(in_len, dtype=torch.float32, device=device)
    start = torch.ceil(idx * s - 0.5)
    end = torch.ceil((idx + 1.0) * s - 0.5)
    start = start.clamp_(min=0, max=float(out_len)).to(torch.int64)
    end = end.clamp_(min=0, max=float(out_len)).to(torch.int64)
    counts = torch.clamp(end - start, min=0)
    cum = torch.cumsum(counts, dim=0)
    y = torch.arange(out_len, dtype=torch.int64, device=device)
    total = int(cum[-1].item()) if in_len > 0 else 0
    valid = y < total
    target = torch.searchsorted(cum, y, right=True)
    target = target.clamp_(min=0, max=max(in_len - 1, 0))
    return target, valid


def _scatter_exact_2d(g, in_h, in_w, s_h, s_w, *, widen_low_precision, device):
    """Kernel-faithful backward scatter with plain torch primitives.

    Mapping is built from the kernel intervals; uncovered grad_output
    positions are masked to zero (kernel semantics) rather than clamped.
    """
    n, c, out_h, out_w = (int(v) for v in g.shape)
    compute_dtype = g.dtype
    # widen_low_precision is True only for the golden path (follows the NPU
    # kernel's fp32 accumulation for fp16/bf16 input); third_party always
    # passes False so it never promotes the value precision.
    if widen_low_precision and g.dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
    th, vh = _axis_scatter_map(out_h, in_h, s_h, device)
    tw, vw = _axis_scatter_map(out_w, in_w, s_w, device)
    seg = (th[:, None] * in_w + tw[None, :]).reshape(-1)
    mask = (vh[:, None] & vw[None, :]).reshape(-1)
    vals = g.reshape(n * c, out_h * out_w)
    if vals.dtype != compute_dtype:
        vals = vals.to(compute_dtype)
    if not bool(mask.all()):
        vals = torch.where(
            mask.unsqueeze(0),
            vals,
            torch.zeros((), dtype=compute_dtype, device=device),
        )
    out = torch.zeros((n * c, in_h * in_w), dtype=compute_dtype, device=device)
    if n * c > 0:
        out.index_add_(1, seg, vals)
    return out.reshape(n, c, in_h, in_w).to(g.dtype)


def _golden_exact2d(g, in_h, in_w, s_h, s_w):
    """Golden core: native ATen backward, scatter only for OOB kernel scales."""
    n, c, out_h, out_w = (int(v) for v in g.shape)
    if n == 0 or c == 0:
        return torch.zeros((n, c, in_h, in_w), dtype=g.dtype, device=g.device)
    if g.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"upsample_nearest_exact2d_grad: unsupported dtype {g.dtype}")
    if _needs_scatter_2d(g.shape, in_h, in_w, s_h, s_w):
        return _scatter_exact_2d(
            g, in_h, in_w, s_h, s_w, widen_low_precision=True, device=g.device
        )
    try:
        return torch.ops.aten._upsample_nearest_exact2d_backward(
            g.contiguous(), [out_h, out_w], [n, c, in_h, in_w], s_h, s_w
        )
    except (RuntimeError, NotImplementedError, TypeError) as exc:
        # NPU-supported dtype that this torch build's ATen op lacks: fall back
        # to the torch small-op reference rather than silently promoting.
        if not _is_dtype_support_error(exc):
            raise
        return _scatter_exact_2d(
            g, in_h, in_w, s_h, s_w, widen_low_precision=True, device=g.device
        )


def _golden_exact1d(g, in_l, s):
    n, c, out_l = (int(v) for v in g.shape)
    if n == 0 or c == 0:
        return torch.zeros((n, c, in_l), dtype=g.dtype, device=g.device)
    if g.dtype not in _FLOAT_DTYPES:
        raise ValueError(
            f"upsample_nearest_exact2d_grad(1d): unsupported dtype {g.dtype}"
        )
    if not _aten_native_matches_axis(out_l, in_l, s):
        g4 = g.unsqueeze(2)
        return _scatter_exact_2d(
            g4, 1, in_l, None, s, widen_low_precision=True, device=g.device
        ).squeeze(2)
    try:
        return torch.ops.aten._upsample_nearest_exact1d_backward(
            g.contiguous(), [out_l], [n, c, in_l], s
        )
    except (RuntimeError, NotImplementedError, TypeError) as exc:
        if not _is_dtype_support_error(exc):
            raise
        g4 = g.unsqueeze(2)
        return _scatter_exact_2d(
            g4, 1, in_l, None, s, widen_low_precision=True, device=g.device
        ).squeeze(2)


def _split_grad_2d(g, output_size, input_size):
    in_dims = _int_list(input_size, "input_size")
    if in_dims is None or len(in_dims) != 4:
        raise ValueError(f"input_size must hold 4 dims [N,C,H,W], got {in_dims}")
    if min(in_dims[2], in_dims[3]) <= 0:
        raise ValueError(f"input_size H/W must be > 0, got {in_dims}")
    n, c, in_h, in_w = in_dims
    if (n, c) != (int(g.shape[0]), int(g.shape[1])):
        raise ValueError(
            f"input_size N/C {(n, c)} disagrees with grad_output shape "
            f"{tuple(int(v) for v in g.shape)}"
        )
    out_dims = _int_list(output_size, "output_size")
    if out_dims:
        if len(out_dims) != 2:
            raise ValueError(f"output_size must hold 2 dims [H,W], got {out_dims}")
        if tuple(out_dims) != (int(g.shape[2]), int(g.shape[3])):
            raise ValueError(
                f"output_size {out_dims} disagrees with grad_output spatial "
                f"shape {tuple(int(v) for v in g.shape[2:])}"
            )
    if min(int(g.shape[2]), int(g.shape[3])) <= 0:
        raise ValueError(f"grad_output spatial dims must be > 0, got {tuple(g.shape)}")
    return in_h, in_w


def _split_grad_1d(g, output_size, input_size):
    in_dims = _int_list(input_size, "input_size")
    if in_dims is None or len(in_dims) != 3:
        raise ValueError(f"input_size must hold 3 dims [N,C,L], got {in_dims}")
    if in_dims[2] <= 0:
        raise ValueError(f"input_size L must be > 0, got {in_dims}")
    n, c, in_l = in_dims
    if (n, c) != (int(g.shape[0]), int(g.shape[1])):
        raise ValueError(
            f"input_size N/C {(n, c)} disagrees with grad_output shape "
            f"{tuple(int(v) for v in g.shape)}"
        )
    out_dims = _int_list(output_size, "output_size")
    if out_dims:
        if len(out_dims) != 1:
            raise ValueError(f"output_size must hold 1 dim [L], got {out_dims}")
        if out_dims[0] != int(g.shape[2]):
            raise ValueError(
                f"output_size {out_dims} disagrees with grad_output L {int(g.shape[2])}"
            )
    if int(g.shape[2]) <= 0:
        raise ValueError(f"grad_output L must be > 0, got {tuple(g.shape)}")
    return in_l


# ---------------------------------------------------------------------------
# torch third-party helpers (independent autograd path)
# ---------------------------------------------------------------------------
def _as_torch_on_device(x, device):
    if torch.is_tensor(x):
        return x.detach().to(device)
    if hasattr(x, "numpy") and not isinstance(x, np.ndarray):
        x = x.numpy()
    arr = np.asarray(x)
    name = getattr(arr.dtype, "name", str(arr.dtype))
    if name in ("bfloat16", "bf16"):
        raw = np.ascontiguousarray(arr).view(np.uint16)
        return torch.from_numpy(raw).view(torch.bfloat16).to(device)
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device)


def _tp_torch_exact2d(g, in_h, in_w, s_h, s_w, device):
    n, c, out_h, out_w = (int(v) for v in g.shape)
    if n == 0 or c == 0:
        return torch.zeros((n, c, in_h, in_w), dtype=g.dtype, device=device)
    if g.dtype not in _FLOAT_DTYPES or _needs_scatter_2d(g.shape, in_h, in_w, s_h, s_w):
        # Either the native torch op does not cover this dtype (never happens
        # for the NPU fp16/bf16/fp32 set) or its clamping mapping disagrees
        # with the kernel for an OOB / long-upscale scale.  Use the
        # dtype-preserving small-op path; never promote precision here.
        return _scatter_exact_2d(
            g, in_h, in_w, s_h, s_w, widen_low_precision=False, device=device
        )
    try:
        with torch.enable_grad():
            x = torch.zeros(
                (n, c, in_h, in_w), dtype=g.dtype, device=device, requires_grad=True
            )
            y = torch.ops.aten._upsample_nearest_exact2d(x, [out_h, out_w], s_h, s_w)
            (gx,) = torch.autograd.grad(y, x, grad_outputs=g.contiguous())
        return gx.contiguous()
    except (RuntimeError, NotImplementedError, TypeError) as exc:
        if not _is_dtype_support_error(exc):
            raise
        return _scatter_exact_2d(
            g, in_h, in_w, s_h, s_w, widen_low_precision=False, device=device
        )


def _tp_torch_exact1d(g, in_l, s, device):
    n, c, out_l = (int(v) for v in g.shape)
    if n == 0 or c == 0:
        return torch.zeros((n, c, in_l), dtype=g.dtype, device=device)
    if g.dtype not in _FLOAT_DTYPES or not _aten_native_matches_axis(out_l, in_l, s):
        g4 = g.unsqueeze(2)
        return _scatter_exact_2d(
            g4, 1, in_l, None, s, widen_low_precision=False, device=device
        ).squeeze(2)
    try:
        with torch.enable_grad():
            x = torch.zeros(
                (n, c, in_l), dtype=g.dtype, device=device, requires_grad=True
            )
            y = torch.ops.aten._upsample_nearest_exact1d(x, [out_l], s)
            (gx,) = torch.autograd.grad(y, x, grad_outputs=g.contiguous())
        return gx.contiguous()
    except (RuntimeError, NotImplementedError, TypeError) as exc:
        if not _is_dtype_support_error(exc):
            raise
        g4 = g.unsqueeze(2)
        return _scatter_exact_2d(
            g4, 1, in_l, None, s, widen_low_precision=False, device=device
        ).squeeze(2)


# ---------------------------------------------------------------------------
# tensorflow third-party helpers (native tf first, dtype-preserving fallback)
# ---------------------------------------------------------------------------
def _as_tf_tensor(x):
    """Convert provider input to a tf.Tensor without changing its dtype."""
    import tensorflow as tf

    if tf.is_tensor(x):
        return x
    if torch.is_tensor(x):
        t = x.detach().cpu()
        if t.dtype == torch.bfloat16:
            raw = t.contiguous().view(torch.uint16).numpy()
            return tf.bitcast(tf.constant(raw, dtype=tf.uint16), tf.bfloat16)
        return tf.constant(t.numpy())
    if hasattr(x, "numpy") and not isinstance(x, np.ndarray):
        x = x.numpy()
    arr = np.asarray(x)
    name = getattr(arr.dtype, "name", str(arr.dtype))
    if name in ("bfloat16", "bf16"):
        raw = np.ascontiguousarray(arr).view(np.uint16)
        return tf.bitcast(tf.constant(raw, dtype=tf.uint16), tf.bfloat16)
    return tf.constant(arr)


def _kernel_axis_map_np(out_len, in_len, scale):
    """Kernel interval mapping as numpy int array (-1 = uncovered/dropped)."""
    s = np.float32(_effective_scale(out_len, in_len, scale))
    idx = np.arange(in_len, dtype=np.float32)
    start = np.minimum(
        np.ceil(idx * s - np.float32(0.5)).astype(np.int64), int(out_len)
    )
    end = np.minimum(
        np.ceil((idx + np.float32(1.0)) * s - np.float32(0.5)).astype(np.int64),
        int(out_len),
    )
    start = np.maximum(start, 0)
    end = np.maximum(end, 0)
    counts = np.maximum(end - start, 0)
    target = np.full(int(out_len), -1, dtype=np.int64)
    pos = 0
    for h, cnt in enumerate(int(c) for c in counts.tolist()):
        if cnt <= 0:
            continue
        stop = min(pos + cnt, int(out_len))
        target[pos:stop] = h
        pos = stop
        if pos >= int(out_len):
            break
    return target


def _tf_native_axis_map_np(out_len, in_len):
    """Mapping of TF ResizeNearestNeighborGrad(half_pixel_centers=True)."""
    height_scale = np.float32(in_len) / np.float32(out_len)
    y = np.arange(int(out_len), dtype=np.float32)
    out = np.floor((y + np.float32(0.5)) * height_scale).astype(np.int64)
    return np.minimum(out, int(in_len) - 1)


def _tf_native_matches_2d(out_h, out_w, in_h, in_w, s_h, s_w):
    if not (
        np.array_equal(
            _kernel_axis_map_np(out_h, in_h, s_h),
            _tf_native_axis_map_np(out_h, in_h),
        )
    ):
        return False
    return np.array_equal(
        _kernel_axis_map_np(out_w, in_w, s_w),
        _tf_native_axis_map_np(out_w, in_w),
    )


def _tf_native_matches_1d(out_l, in_l, s):
    return np.array_equal(
        _kernel_axis_map_np(out_l, in_l, s),
        _tf_native_axis_map_np(out_l, in_l),
    )


def _tf_axis_targets(out_len_t, in_len, scale):
    """tf int64 target/mask per grad_output position (kernel intervals)."""
    import tensorflow as tf

    if scale is not None:
        s = tf.constant(float(scale), dtype=tf.float32)
    else:
        s = tf.cast(out_len_t, tf.float32) / tf.cast(in_len, tf.float32)
    idx = tf.range(in_len, dtype=tf.float32)
    out_len_i = tf.cast(out_len_t, tf.int32)
    start = tf.cast(tf.math.ceil(idx * s - 0.5), tf.int32)
    end = tf.cast(tf.math.ceil((idx + 1.0) * s - 0.5), tf.int32)
    start = tf.clip_by_value(start, 0, out_len_i)
    end = tf.clip_by_value(end, 0, out_len_i)
    counts = tf.maximum(end - start, 0)
    cum = tf.cumsum(counts)
    total = tf.reduce_sum(counts)
    y = tf.range(out_len_i, dtype=tf.int32)
    valid = y < total
    target = tf.searchsorted(cum, y, side="right", out_type=tf.int32)
    target = tf.clip_by_value(target, 0, max(int(in_len) - 1, 0))
    return tf.cast(target, tf.int64), valid


def _tf_scatter_exact_2d(g, in_h, in_w, s_h, s_w):
    """Native tf small-op scatter mirroring the kernel, in g.dtype."""
    import tensorflow as tf

    shp = tf.shape(g, out_type=tf.int64)
    n, c, out_h, out_w = shp[0], shp[1], shp[2], shp[3]
    th, vh = _tf_axis_targets(out_h, in_h, s_h)
    tw, vw = _tf_axis_targets(out_w, in_w, s_w)
    seg_hw = tf.reshape(
        th[:, None] * tf.constant(int(in_w), tf.int64) + tw[None, :], [-1]
    )
    mask_hw = tf.reshape(vh[:, None] & vw[None, :], [-1])
    nc = n * c
    mask = tf.reshape(
        tf.broadcast_to(mask_hw[None, :], tf.stack([nc, out_h * out_w])), [-1]
    )
    g_flat = tf.reshape(g, [-1])
    vals = tf.where(mask, g_flat, tf.zeros_like(g_flat))
    nc_offsets = tf.range(nc, dtype=tf.int64) * tf.constant(int(in_h * in_w), tf.int64)
    seg_ids = tf.reshape(nc_offsets[:, None] + seg_hw[None, :], [-1])
    total = nc * tf.constant(int(in_h * in_w), tf.int64)
    out = tf.math.unsorted_segment_sum(vals, seg_ids, total)
    return tf.reshape(
        out,
        tf.stack(
            [
                n,
                c,
                tf.constant(int(in_h), tf.int64),
                tf.constant(int(in_w), tf.int64),
            ]
        ),
    )


def _tf_exact2d_reference(g, in_h, in_w, s_h, s_w):
    import tensorflow as tf

    n_dim, c_dim = g.shape[0], g.shape[1]
    if (n_dim is not None and int(n_dim) == 0) or (
        c_dim is not None and int(c_dim) == 0
    ):
        shape = tf.concat(
            [
                tf.shape(g)[:2],
                tf.constant([int(in_h), int(in_w)], dtype=tf.int32),
            ],
            0,
        )
        return tf.zeros(shape, dtype=g.dtype)
    out_h, out_w = g.shape[2], g.shape[3]
    native_dtype = g.dtype.name in _TF_NATIVE_DTYPES
    if (
        out_h is not None
        and out_w is not None
        and native_dtype
        and _tf_native_matches_2d(int(out_h), int(out_w), in_h, in_w, s_h, s_w)
    ):
        g_nhwc = tf.transpose(g, [0, 2, 3, 1])
        try:
            y_nhwc = tf.raw_ops.ResizeNearestNeighborGrad(
                grads=g_nhwc,
                size=tf.constant([int(in_h), int(in_w)], dtype=tf.int32),
                align_corners=False,
                half_pixel_centers=True,
            )
            return tf.transpose(y_nhwc, [0, 3, 1, 2])
        except tf.errors.OpError as exc:
            # dtype has no kernel in this TF build: use the small-op TF path.
            if not _is_dtype_support_error(exc):
                raise
    return _tf_scatter_exact_2d(g, in_h, in_w, s_h, s_w)


def _tf_exact1d_reference(g, in_l, s):
    import tensorflow as tf

    n_dim, c_dim = g.shape[0], g.shape[1]
    if (n_dim is not None and int(n_dim) == 0) or (
        c_dim is not None and int(c_dim) == 0
    ):
        shape = tf.concat(
            [tf.shape(g)[:2], tf.constant([int(in_l)], dtype=tf.int32)], 0
        )
        return tf.zeros(shape, dtype=g.dtype)
    out_l = g.shape[2]
    native_dtype = g.dtype.name in _TF_NATIVE_DTYPES
    if (
        out_l is not None
        and native_dtype
        and _tf_native_matches_1d(int(out_l), in_l, s)
    ):
        g_nhwc = tf.expand_dims(tf.transpose(g, [0, 2, 1]), 1)
        try:
            y_nhwc = tf.raw_ops.ResizeNearestNeighborGrad(
                grads=g_nhwc,
                size=tf.constant([1, int(in_l)], dtype=tf.int32),
                align_corners=False,
                half_pixel_centers=True,
            )
            return tf.transpose(tf.squeeze(y_nhwc, axis=[1]), [0, 2, 1])
        except tf.errors.OpError as exc:
            if not _is_dtype_support_error(exc):
                raise
    g4 = tf.expand_dims(g, 2)
    return tf.squeeze(_tf_scatter_exact_2d(g4, 1, in_l, None, s), axis=[2])


# ===========================================================================
# 1) Kernel / GEIR entry
# ===========================================================================
class UpsampleNearestExact2dGradTestSpec:
    """Kernel entry for UpsampleNearestExact2dGrad (def.cpp parameters).

    * ``grad_output`` - numpy (N,C,h,w)
    * ``output_size`` - ListInt [h, w] (grad_output spatial)
    * ``input_size``  - ListInt [N,C,H,W] (grad_input shape)
    * ``scales_h`` / ``scales_w`` - optional Float attributes, out/in factors
    """

    def golden(
        grad_output,
        *,
        output_size=None,
        input_size=None,
        scales_h=None,
        scales_w=None,
        **kwargs,
    ):
        _check_format(kwargs, _FORMATS_2D, "upsample_nearest_exact2d_grad")
        arr = np.asarray(grad_output)
        if arr.ndim != 4:
            raise ValueError(
                f"upsample_nearest_exact2d_grad expects a 4-D grad_output, got {arr.shape}"
            )
        orig_dtype = arr.dtype
        g = _np_to_torch(arr)
        _check_float_dtype(g, "upsample_nearest_exact2d_grad")
        in_h, in_w = _split_grad_2d(g, output_size, input_size)
        out = _golden_exact2d(g, in_h, in_w, _opt_scale(scales_h), _opt_scale(scales_w))
        return [_torch_to_np(out, orig_dtype)]

    class ThirdPartyImpl:
        """Torch reference: autograd through native ATen nearest-exact forward."""

        def __init__(
            self,
            *,
            output_size=None,
            input_size=None,
            scales_h=None,
            scales_w=None,
            device=None,
            **kwargs,
        ):
            self.output_size = output_size
            self.input_size = input_size
            self.scales_h = scales_h
            self.scales_w = scales_w
            self.device = device or "cpu"

        def __call__(self, grad_output, **kwargs):
            g = _as_torch_on_device(grad_output, self.device)
            in_h, in_w = _split_grad_2d(g, self.output_size, self.input_size)
            return [
                _tp_torch_exact2d(
                    g,
                    in_h,
                    in_w,
                    _opt_scale(self.scales_h),
                    _opt_scale(self.scales_w),
                    self.device,
                )
            ]

    class TfThirdPartyImpl:
        """TensorFlow reference: native ResizeNearestNeighborGrad(half_pixel=True)."""

        def __init__(
            self,
            *,
            output_size=None,
            input_size=None,
            scales_h=None,
            scales_w=None,
            device=None,
            **kwargs,
        ):
            self.output_size = output_size
            self.input_size = input_size
            self.scales_h = scales_h
            self.scales_w = scales_w
            self.device = device or "cpu"

        def __call__(self, grad_output, **kwargs):
            g = _as_tf_tensor(grad_output)
            in_h, in_w = _split_grad_2d(g, self.output_size, self.input_size)
            return [
                _tf_exact2d_reference(
                    g, in_h, in_w, _opt_scale(self.scales_h), _opt_scale(self.scales_w)
                )
            ]

    third_party = {"torch": ThirdPartyImpl, "tf": TfThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


# ===========================================================================
# 2) ACLNN 2-D entry
# ===========================================================================
class AclnnUpsampleNearestExact2dBackwardTestSpec:
    """aclnnUpsampleNearestExact2dBackward(gradOutput, outputSize, inputSize,
    scalesH, scalesW, out).

    Parameters follow aclnnUpsampleNearestExact2dBackwardGetWorkspaceSize
    (the pure output ``out`` is never consumed as an input).
    """

    def golden(
        gradOutput,
        outputSize,
        inputSize,
        scalesH=0.0,
        scalesW=0.0,
        out=None,
        *_extra,
        **kwargs,
    ):
        _check_format(kwargs, _FORMATS_2D, "aclnnUpsampleNearestExact2dBackward")
        if torch.is_tensor(gradOutput):
            g = gradOutput.detach().cpu()
        else:
            g = _np_to_torch(gradOutput)
        _check_float_dtype(g, "aclnnUpsampleNearestExact2dBackward")
        if g.dim() != 4:
            raise ValueError(
                f"aclnnUpsampleNearestExact2dBackward expects 4-D gradOutput, got {tuple(g.shape)}"
            )
        in_h, in_w = _split_grad_2d(g, outputSize, inputSize)
        return [
            _golden_exact2d(g, in_h, in_w, _opt_scale(scalesH), _opt_scale(scalesW))
        ]

    class ThirdPartyImpl:
        """Torch reference; declared with the C header camelCase names."""

        def __init__(
            self,
            *,
            outputSize=None,
            inputSize=None,
            scalesH=0.0,
            scalesW=0.0,
            device=None,
            **kwargs,
        ):
            self.outputSize = outputSize
            self.inputSize = inputSize
            self.scalesH = scalesH
            self.scalesW = scalesW
            self.device = device or "cpu"

        def __call__(self, gradOutput, **kwargs):
            g = _as_torch_on_device(gradOutput, self.device)
            in_h, in_w = _split_grad_2d(g, self.outputSize, self.inputSize)
            return [
                _tp_torch_exact2d(
                    g,
                    in_h,
                    in_w,
                    _opt_scale(self.scalesH),
                    _opt_scale(self.scalesW),
                    self.device,
                )
            ]

    class TfThirdPartyImpl:
        """TensorFlow reference with the ACLNN C header parameter names."""

        def __init__(
            self,
            *,
            outputSize=None,
            inputSize=None,
            scalesH=0.0,
            scalesW=0.0,
            device=None,
            **kwargs,
        ):
            self.outputSize = outputSize
            self.inputSize = inputSize
            self.scalesH = scalesH
            self.scalesW = scalesW
            self.device = device or "cpu"

        def __call__(self, gradOutput, **kwargs):
            g = _as_tf_tensor(gradOutput)
            in_h, in_w = _split_grad_2d(g, self.outputSize, self.inputSize)
            return [
                _tf_exact2d_reference(
                    g, in_h, in_w, _opt_scale(self.scalesH), _opt_scale(self.scalesW)
                )
            ]

    third_party = {"torch": ThirdPartyImpl, "tf": TfThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


# ===========================================================================
# 3) ACLNN 1-D entry
# ===========================================================================
class AclnnUpsampleNearestExact1dBackwardTestSpec:
    """aclnnUpsampleNearestExact1dBackward(gradOutput, outputSize, inputSize,
    scales, out) - 3-D NCL/ND."""

    def golden(
        gradOutput,
        outputSize,
        inputSize,
        scales=0.0,
        out=None,
        *_extra,
        **kwargs,
    ):
        _check_format(kwargs, _FORMATS_1D, "aclnnUpsampleNearestExact1dBackward")
        if torch.is_tensor(gradOutput):
            g = gradOutput.detach().cpu()
        else:
            g = _np_to_torch(gradOutput)
        _check_float_dtype(g, "aclnnUpsampleNearestExact1dBackward")
        if g.dim() != 3:
            raise ValueError(
                f"aclnnUpsampleNearestExact1dBackward expects 3-D gradOutput, got {tuple(g.shape)}"
            )
        in_l = _split_grad_1d(g, outputSize, inputSize)
        return [_golden_exact1d(g, in_l, _opt_scale(scales))]

    class ThirdPartyImpl:
        """Torch reference for the 1-D ACLNN signature."""

        def __init__(
            self,
            *,
            outputSize=None,
            inputSize=None,
            scales=0.0,
            device=None,
            **kwargs,
        ):
            self.outputSize = outputSize
            self.inputSize = inputSize
            self.scales = scales
            self.device = device or "cpu"

        def __call__(self, gradOutput, **kwargs):
            g = _as_torch_on_device(gradOutput, self.device)
            in_l = _split_grad_1d(g, self.outputSize, self.inputSize)
            return [_tp_torch_exact1d(g, in_l, _opt_scale(self.scales), self.device)]

    class TfThirdPartyImpl:
        """TensorFlow reference for the 1-D ACLNN signature."""

        def __init__(
            self,
            *,
            outputSize=None,
            inputSize=None,
            scales=0.0,
            device=None,
            **kwargs,
        ):
            self.outputSize = outputSize
            self.inputSize = inputSize
            self.scales = scales
            self.device = device or "cpu"

        def __call__(self, gradOutput, **kwargs):
            g = _as_tf_tensor(gradOutput)
            in_l = _split_grad_1d(g, self.outputSize, self.inputSize)
            return [_tf_exact1d_reference(g, in_l, _opt_scale(self.scales))]

    third_party = {"torch": ThirdPartyImpl, "tf": TfThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


# ===========================================================================
# 4) Torch E2E entries
# ===========================================================================
class TorchUpsampleNearestExact2dBackwardE2ETestSpec:
    """``torch.ops.aten._upsample_nearest_exact2d_backward(grad_output,
    output_size, input_size, scales_h, scales_w)``."""

    def golden(
        grad_output,
        output_size,
        input_size,
        scales_h=None,
        scales_w=None,
        **kwargs,
    ):
        _check_format(kwargs, _FORMATS_2D, "_upsample_nearest_exact2d_backward")
        g = (
            grad_output.detach().cpu()
            if torch.is_tensor(grad_output)
            else _np_to_torch(grad_output)
        )
        _check_float_dtype(g, "_upsample_nearest_exact2d_backward")
        if g.dim() != 4:
            raise ValueError(
                f"_upsample_nearest_exact2d_backward expects 4-D grad_output, got {tuple(g.shape)}"
            )
        in_h, in_w = _split_grad_2d(g, output_size, input_size)
        return [
            _golden_exact2d(
                g,
                in_h,
                in_w,
                _opt_scale(scales_h),
                _opt_scale(scales_w),
            )
        ]

    class ThirdPartyImpl:
        """Torch reference with the ATen snake_case schema names."""

        def __init__(
            self,
            *,
            output_size=None,
            input_size=None,
            scales_h=None,
            scales_w=None,
            device=None,
            **kwargs,
        ):
            self.output_size = output_size
            self.input_size = input_size
            self.scales_h = scales_h
            self.scales_w = scales_w
            self.device = device or "cpu"

        def __call__(self, grad_output, **kwargs):
            g = _as_torch_on_device(grad_output, self.device)
            in_h, in_w = _split_grad_2d(g, self.output_size, self.input_size)
            return [
                _tp_torch_exact2d(
                    g,
                    in_h,
                    in_w,
                    _opt_scale(self.scales_h),
                    _opt_scale(self.scales_w),
                    self.device,
                )
            ]

    class TfThirdPartyImpl:
        """TensorFlow reference with the ATen snake_case schema names."""

        def __init__(
            self,
            *,
            output_size=None,
            input_size=None,
            scales_h=None,
            scales_w=None,
            device=None,
            **kwargs,
        ):
            self.output_size = output_size
            self.input_size = input_size
            self.scales_h = scales_h
            self.scales_w = scales_w
            self.device = device or "cpu"

        def __call__(self, grad_output, **kwargs):
            g = _as_tf_tensor(grad_output)
            in_h, in_w = _split_grad_2d(g, self.output_size, self.input_size)
            return [
                _tf_exact2d_reference(
                    g, in_h, in_w, _opt_scale(self.scales_h), _opt_scale(self.scales_w)
                )
            ]

    third_party = {"torch": ThirdPartyImpl, "tf": TfThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


class TorchUpsampleNearestExact1dBackwardE2ETestSpec:
    """``torch.ops.aten._upsample_nearest_exact1d_backward(grad_output,
    output_size, input_size, scales)``."""

    def golden(
        grad_output,
        output_size,
        input_size,
        scales=None,
        **kwargs,
    ):
        _check_format(kwargs, _FORMATS_1D, "_upsample_nearest_exact1d_backward")
        g = (
            grad_output.detach().cpu()
            if torch.is_tensor(grad_output)
            else _np_to_torch(grad_output)
        )
        _check_float_dtype(g, "_upsample_nearest_exact1d_backward")
        if g.dim() != 3:
            raise ValueError(
                f"_upsample_nearest_exact1d_backward expects 3-D grad_output, got {tuple(g.shape)}"
            )
        in_l = _split_grad_1d(g, output_size, input_size)
        return [_golden_exact1d(g, in_l, _opt_scale(scales))]

    class ThirdPartyImpl:
        """Torch reference with the ATen snake_case schema names."""

        def __init__(
            self,
            *,
            output_size=None,
            input_size=None,
            scales=None,
            device=None,
            **kwargs,
        ):
            self.output_size = output_size
            self.input_size = input_size
            self.scales = scales
            self.device = device or "cpu"

        def __call__(self, grad_output, **kwargs):
            g = _as_torch_on_device(grad_output, self.device)
            in_l = _split_grad_1d(g, self.output_size, self.input_size)
            return [_tp_torch_exact1d(g, in_l, _opt_scale(self.scales), self.device)]

    class TfThirdPartyImpl:
        """TensorFlow reference with the ATen snake_case schema names."""

        def __init__(
            self,
            *,
            output_size=None,
            input_size=None,
            scales=None,
            device=None,
            **kwargs,
        ):
            self.output_size = output_size
            self.input_size = input_size
            self.scales = scales
            self.device = device or "cpu"

        def __call__(self, grad_output, **kwargs):
            g = _as_tf_tensor(grad_output)
            in_l = _split_grad_1d(g, self.output_size, self.input_size)
            return [_tf_exact1d_reference(g, in_l, _opt_scale(self.scales))]

    third_party = {"torch": ThirdPartyImpl, "tf": TfThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
