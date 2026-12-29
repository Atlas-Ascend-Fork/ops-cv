#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""ACLNN V2 golden for 2-D bilinear backward."""

import numpy as np
import torch

__spec__ = {
    "aclnnUpsampleBilinear2dBackwardV2": ("AclnnUpsampleBilinear2dBackwardV2TestSpec"),
}

_CHANNELS_LAST_FORMATS = ("NHWC",)
_SUPPORTED_FORMATS = ("ND", "NCHW", "NHWC")


def _as_torch(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if not isinstance(value, np.ndarray) and hasattr(value, "numpy"):
        value = value.numpy()
    arr = np.ascontiguousarray(np.asarray(value))
    if arr.dtype.name in ("bfloat16", "bf16"):
        return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _int_list(value, name, expected_size):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    values = [int(v) for v in np.asarray(value).reshape(-1)]
    if len(values) != expected_size:
        raise ValueError(f"{name} must contain {expected_size} elements, got {values}")
    return values


def _opt_scale(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu().reshape(-1)
        if value.numel() != 1:
            raise ValueError(f"scale must be a scalar, got shape {tuple(value.shape)}")
        value = value[0].item()
    else:
        arr = np.asarray(value).reshape(-1)
        if arr.size != 1:
            raise ValueError(f"scale must be a scalar, got {value!r}")
        value = arr[0]
    scale = float(value)
    return scale if scale > 0.0 else None


def _explicit_format(kwargs):
    for key in ("input_formats", "tensor_formats"):
        formats = kwargs.get(key)
        if not formats:
            continue
        value = formats if isinstance(formats, str) else formats[0]
        if value:
            fmt = str(value).strip().upper()
            if fmt not in _SUPPORTED_FORMATS:
                raise ValueError(
                    "aclnnUpsampleBilinear2dBackwardV2 supports NCHW/NHWC only, "
                    f"got {fmt!r}"
                )
            return fmt
    return None


def _aclnn_format(kwargs):
    return _explicit_format(kwargs) or "ND"


def _require_cpu_torch(device):
    dev = str(device or "cpu").strip().lower()
    if dev not in ("", "cpu", "cpu:0"):
        raise NotImplementedError(
            "The ATen golden runs in float64 on CPU; running it on NPU would "
            "route the reference back to the ACLNN operator under test"
        )
    return "cpu"


def _torch_drops_scale(grad, input_size, align_corners, scale_h, scale_w):
    """ATen drops an explicit scale on one equal axis, but not on both."""
    if align_corners:
        return False
    if int(grad.shape[2]) == input_size[2] and int(grad.shape[3]) == input_size[3]:
        return False
    return (
        int(grad.shape[2]) == input_size[2] and scale_h is not None and scale_h != 1.0
    ) or (
        int(grad.shape[3]) == input_size[3] and scale_w is not None and scale_w != 1.0
    )


def _axis_weights(input_length, output_length, scale, device):
    real_scale = 1.0 / scale if scale is not None else input_length / output_length
    coordinates = (
        torch.arange(output_length, dtype=torch.float64, device=device) + 0.5
    ) * real_scale - 0.5
    coordinates = coordinates.clamp(min=0.0)
    left = torch.floor(coordinates).to(torch.int64).clamp(max=input_length - 1)
    right = (left + 1).clamp(max=input_length - 1)
    fraction = (coordinates - left).clamp(0.0, 1.0)
    return left, right, fraction


def _composite_bilinear_backward(grad, input_size, scale_h, scale_w):
    """FP64 interface-formula fallback for one equal-axis ATen shortcut.

    When both spatial axes are equal, callers use ATen directly to preserve
    PyTorch's identity-gradient behavior even for non-unit explicit scales.
    """
    n, c, output_h, output_w = (int(v) for v in grad.shape)
    input_h, input_w = input_size[2:]
    top, bottom, fraction_y = _axis_weights(input_h, output_h, scale_h, grad.device)
    left, right, fraction_x = _axis_weights(input_w, output_w, scale_w, grad.device)
    result = grad.new_zeros((n, c, input_h * input_w))
    for row, weight_y in ((top, 1.0 - fraction_y), (bottom, fraction_y)):
        for column, weight_x in ((left, 1.0 - fraction_x), (right, fraction_x)):
            indices = (row[:, None] * input_w + column[None, :]).reshape(-1)
            weights = (weight_y[:, None] * weight_x[None, :]).reshape(-1)
            source = (grad * weights.reshape(1, 1, output_h, output_w)).reshape(
                n, c, output_h * output_w
            )
            result.index_add_(2, indices, source)
    return result.reshape(n, c, input_h, input_w)


def _layout_scale_match(output_size, input_size, scale_h, scale_w, channels_last):
    input_h, input_w = (
        (input_size[1], input_size[2])
        if channels_last
        else (input_size[2], input_size[3])
    )
    for input_length, output_length, scale in (
        (input_h, output_size[0], _opt_scale(scale_h)),
        (input_w, output_size[1], _opt_scale(scale_w)),
    ):
        if scale is not None and int(np.floor(input_length * scale)) != output_length:
            return False
    return True


def _third_party_channels_last(
    kwargs,
    grad_out,
    output_size,
    input_size,
    scales_h,
    scales_w,
    call_kwargs=None,
):
    fmt = _explicit_format(call_kwargs or {}) or _explicit_format(kwargs)
    if fmt is not None:
        return fmt in _CHANNELS_LAST_FORMATS

    grad = _as_torch(grad_out)
    if grad.dim() != 4:
        return False
    osize = _int_list(output_size, "outputSize", 2)
    isize = _int_list(input_size, "inputSize", 4)
    nchw_match = tuple(grad.shape[2:]) == tuple(osize) and tuple(
        grad.shape[:2]
    ) == tuple(isize[:2])
    nhwc_match = tuple(grad.shape[1:3]) == tuple(osize) and (
        int(grad.shape[0]),
        int(grad.shape[3]),
    ) == (isize[0], isize[3])
    if nchw_match != nhwc_match:
        return nhwc_match
    if not nchw_match:
        return False

    nchw_scale_match = _layout_scale_match(osize, isize, scales_h, scales_w, False)
    nhwc_scale_match = _layout_scale_match(osize, isize, scales_h, scales_w, True)
    if nchw_scale_match != nhwc_scale_match:
        return nhwc_scale_match
    raise ValueError(
        "Cannot reliably infer NCHW/NHWC from gradOut, outputSize, inputSize "
        "and explicit scales; pass input_formats or tensor_formats explicitly"
    )


def _bilinear_backward(
    grad_out,
    output_size,
    input_size,
    align_corners,
    scales_h,
    scales_w,
    channels_last,
    device="cpu",
    allow_composite=True,
):
    grad = _as_torch(grad_out)
    out_dtype = grad.dtype
    if grad.dim() != 4:
        raise ValueError(f"gradOut must be 4-D, got {tuple(grad.shape)}")

    osize = _int_list(output_size, "outputSize", 2)
    isize = _int_list(input_size, "inputSize", 4)
    if channels_last:
        grad = torch.movedim(grad, -1, 1)
        isize = [isize[0], isize[3], isize[1], isize[2]]

    if tuple(grad.shape[2:]) != tuple(osize):
        raise ValueError(
            f"outputSize {osize} disagrees with gradOut spatial shape "
            f"{tuple(grad.shape[2:])}"
        )
    if tuple(grad.shape[:2]) != tuple(isize[:2]):
        raise ValueError(
            f"inputSize N/C {isize[:2]} disagrees with gradOut N/C "
            f"{list(grad.shape[:2])}"
        )

    align_corners = bool(align_corners)
    scale_h = None if align_corners else _opt_scale(scales_h)
    scale_w = None if align_corners else _opt_scale(scales_w)
    grad = grad.to(device).to(torch.float64).contiguous()
    if _torch_drops_scale(grad, isize, align_corners, scale_h, scale_w):
        if not allow_composite:
            raise NotImplementedError(
                "ATen upsample_bilinear2d_backward ignores a non-unit explicit "
                "scale on exactly one equal-length spatial axis; use the FP64 "
                "interface-formula golden instead of sharing this ATen result"
            )
        result = _composite_bilinear_backward(grad, isize, scale_h, scale_w)
    else:
        result = torch.ops.aten.upsample_bilinear2d_backward(
            grad,
            osize,
            isize,
            align_corners,
            scale_h,
            scale_w,
        )
    if channels_last:
        result = torch.movedim(result, 1, -1)
    return result.contiguous().to(out_dtype)


class AclnnUpsampleBilinear2dBackwardV2TestSpec:
    """Golden for aclnnUpsampleBilinear2dBackwardV2.

    The C signature is (gradOut, outputSize, inputSize, alignCorners,
    scalesH, scalesW, out). ATen or Torch primitives compute the reference in
    float64 and the result is cast back to gradOut's dtype, which is also
    out's required dtype. NHWC inputSize is {N,H,W,C}; ATen requires {N,C,H,W}.
    """

    @staticmethod
    def golden(
        gradOut,
        outputSize,
        inputSize,
        alignCorners,
        scalesH,
        scalesW,
        out=None,
        **kwargs,
    ):
        del out
        channels_last = _aclnn_format(kwargs) in _CHANNELS_LAST_FORMATS
        return [
            _bilinear_backward(
                gradOut,
                outputSize,
                inputSize,
                alignCorners,
                scalesH,
                scalesW,
                channels_last,
            )
        ]

    class ThirdPartyImpl:
        """ATen provider with parameter names from the ACLNN C header.

        Call-stage formats take precedence over constructor-stage formats.
        Without explicit formats, shape matching and the V2 scale constraint
        must identify one layout; unresolved ambiguity is reported explicitly.
        """

        def __init__(self, *, device=None, **kwargs):
            self.device = _require_cpu_torch(device)
            self.format_kwargs = kwargs

        def __call__(
            self,
            gradOut,
            outputSize,
            inputSize,
            alignCorners,
            scalesH,
            scalesW,
            **kwargs,
        ):
            return [
                _bilinear_backward(
                    gradOut,
                    outputSize,
                    inputSize,
                    alignCorners,
                    scalesH,
                    scalesW,
                    _third_party_channels_last(
                        self.format_kwargs,
                        gradOut,
                        outputSize,
                        inputSize,
                        scalesH,
                        scalesW,
                        call_kwargs=kwargs,
                    ),
                    self.device,
                    allow_composite=False,
                )
            ]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {
        "float32": {"standard": "mix_tolerance"},
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
    }
