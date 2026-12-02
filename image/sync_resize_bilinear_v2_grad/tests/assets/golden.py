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

"""Kernel/GEIR references for SyncResizeBilinearV2Grad.
Golden uses FP64 scatter with zero-weight masking; the independent torch reference uses gather + autograd."""

__spec__ = {
    "sync_resize_bilinear_v2_grad": "SyncResizeBilinearV2GradKernelSpec",
}

import numpy


def _spatial_shapes(grads, original_image, size, ori_image_size, **kwargs):
    """Resolve optional sizes from the declared layout (NCHW by default)."""
    shape = tuple(grads.shape)
    original_shape = tuple(original_image.shape)
    if len(shape) != 4 or len(original_shape) != 4:
        raise ValueError("grads and original_image must have rank 4")
    if min(*shape, *original_shape) <= 0:
        raise ValueError("all input dimensions must be positive")
    size = tuple(int(v) for v in (() if size is None else size))
    ori_image_size = tuple(
        int(v) for v in (() if ori_image_size is None else ori_image_size)
    )
    if len(size) not in (0, 2) or len(ori_image_size) not in (0, 2):
        raise ValueError(
            "size and ori_image_size must be empty or contain two elements"
        )
    formats = kwargs.get("input_formats") or kwargs.get("tensor_formats") or ()
    declared_format = str(formats[0]).upper() if formats and formats[0] else None
    candidates = []
    for fmt, channel, spatial in (("NCHW", 1, (2, 3)), ("NHWC", 3, (1, 2))):
        dims = tuple(shape[i] for i in spatial)
        original_dims = tuple(original_shape[i] for i in spatial)
        if (
            (declared_format is None or declared_format == fmt)
            and shape[0] == original_shape[0]
            and shape[channel] == original_shape[channel]
            and (not size or size == dims)
            and (not ori_image_size or ori_image_size == original_dims)
        ):
            candidates.append((fmt, dims, original_dims))
    if not candidates:
        raise ValueError(
            "input shapes, layout and spatial size attributes do not agree"
        )
    return candidates[0]


def _to_torch(t):
    import torch

    if hasattr(t, "detach"):
        return t.detach().cpu()
    return torch.from_numpy(numpy.ascontiguousarray(t))


class SyncResizeBilinearV2GradKernelSpec:
    """SyncResizeBilinearV2Grad kernel/geir 测试规范（TTK kernel 通路）。"""

    # Cross-check NPU, golden and the independent torch reference.
    tolerance = {
        "float32": {"standard": "cross_check"},
    }

    @staticmethod
    def golden(
        grads,
        original_image,
        size=None,
        ori_image_size=None,
        src_start_w=0,
        dst_start_w=0,
        align_corners=False,
        half_pixel_centers=False,
        y=None,
        **kwargs,
    ):
        """Accept tensors plus named attributes; infer output dtype from output_dtypes when y is absent."""
        import torch

        fmt, _, (h0, w0) = _spatial_shapes(
            grads, original_image, size, ori_image_size, **kwargs
        )
        if align_corners and half_pixel_centers:
            raise ValueError("align_corners and half_pixel_centers cannot both be true")

        if y is None:
            out_dt = "float32"
            odt = kwargs.get("output_dtypes") or ()
            if odt and odt[0]:
                out_dt = str(odt[0])
            y = numpy.empty((0,), dtype=out_dt)

        g = _to_torch(grads).to(torch.float64)
        if fmt == "NHWC":
            g = g.permute(0, 3, 1, 2)
        n, c, h1, w1 = g.shape
        src_start_w = int(src_start_w)
        dst_start_w = int(dst_start_w)
        align_corners = bool(align_corners)
        half_pixel = bool(half_pixel_centers)

        # 精确有理映射：srcPos(i) = (numBase + i*numStep) / den（int64精确），
        # 再转f64。整点位置（den | num）下远端权重按位精确为0，与kernel的
        # 整数零权重判定一致（fp32/f64 scale在整点边界有舍入漂移）。
        def _rational(s_in, s_out, shift, off, count):
            i = torch.arange(count, dtype=torch.int64)
            if s_out < 2:
                num = torch.zeros(count, dtype=torch.int64)
                den = 1
            elif half_pixel:
                num = (2 * (i + off) + 1) * s_in - (1 + 2 * shift) * s_out
                den = 2 * s_out
            elif align_corners:
                num = (i + off) * (s_in - 1) - shift * (s_out - 1)
                den = s_out - 1
            else:
                num = (i + off) * s_in - shift * s_out
                den = s_out
            return num.to(torch.float64) / den

        src_h = torch.clamp(_rational(h0, h1, 0, 0, h1), min=0.0)
        # Clamp width coordinates to valid border pixels before forming scatter indices.
        src_w = torch.clamp(
            _rational(w0, w1, src_start_w, dst_start_w, w1), min=0.0, max=float(w0 - 1)
        )

        h0i = torch.floor(src_h).to(torch.int64)
        w0i = torch.floor(src_w).to(torch.int64)
        rh = src_h - h0i.to(torch.float64)
        lh = 1.0 - rh
        rw = src_w - w0i.to(torch.float64)
        lw = 1.0 - rw
        dh = (h0i < h0 - 1).to(torch.int64)
        dw = (w0i < w0 - 1).to(torch.int64)

        out = torch.zeros((n, c, h0 * w0), dtype=torch.float64)
        gf = g.reshape(n, c, h1 * w1)
        # 2x2 双线性散射：每样本四角展开后单趟 index_add_，索引按
        # (i, j, corner) 顺序排列，与逐样本循环的累加顺序一致。
        ih = torch.stack((h0i, h0i, h0i + dh, h0i + dh), dim=0)  # (4, h1)
        iw = torch.stack((w0i, w0i + dw, w0i, w0i + dw), dim=0)  # (4, w1)
        wt = torch.stack(
            (
                lh[:, None] * lw[None, :],
                lh[:, None] * rw[None, :],
                rh[:, None] * lw[None, :],
                rh[:, None] * rw[None, :],
            ),
            dim=0,
        )  # (4, h1, w1)
        lin = (
            (ih[:, :, None] * w0 + iw[:, None, :]).permute(1, 2, 0).reshape(-1)
        )  # (4L,)
        wf = wt.permute(1, 2, 0).reshape(-1)  # (4L,)
        # 零权重项不散射：精确数学下 tent 权重为 0 的样本不携带任何
        # 质量；直接相乘会把 NaN/Inf 梯度（数据范围用例）以 0*NaN
        # 的形式污染本应为 0 的元素。
        contrib = torch.where(
            wf.reshape(h1 * w1, 4) != 0,
            gf.unsqueeze(-1) * wf.reshape(1, 1, h1 * w1, 4),
            0.0,
        )
        out.index_add_(2, lin, contrib.reshape(n, c, h1 * w1 * 4))

        out = out.reshape(n, c, h0, w0)
        if fmt == "NHWC":
            out = out.permute(0, 2, 3, 1).contiguous()
        # f64→f16 的最终 cast 用 numpy astype（单步舍入，数学真值）：
        # torch 的 .to(torch.float16) 经 f32 双舍入，约 6e-5 比例元素差
        # 1 ulp（f64→f32 两种实现逐位一致，fp32 输出不受影响）。
        out_np = out.numpy().astype(_to_torch(y).numpy().dtype)
        if hasattr(y, "detach"):
            return [torch.from_numpy(out_np)]
        return [out_np]

    class ThirdPartyImpl:
        """Independent reference: nonzero forward gathers followed by autograd.

        Preserve the executor's input device. Prepare indices and conversions in
        __init__; __call__ builds the forward graph and evaluates its VJP.
        The executor determines whether construction is inside its profiler.
        """

        def __init__(
            self,
            grads,
            original_image,
            size=None,
            ori_image_size=None,
            src_start_w=0,
            dst_start_w=0,
            align_corners=False,
            half_pixel_centers=False,
            **kwargs,
        ):
            import torch

            fmt, (h1, w1), (h0, w0) = _spatial_shapes(
                grads, original_image, size, ori_image_size, **kwargs
            )
            if align_corners and half_pixel_centers:
                raise ValueError(
                    "align_corners and half_pixel_centers cannot both be true"
                )
            self.nchw = fmt == "NCHW"
            g = grads.detach()
            self.device = g.device
            self.out_dtype = original_image.dtype
            self.n = g.shape[0]
            self.c = g.shape[1] if self.nchw else g.shape[3]
            self.h0, self.w0 = h0, w0
            max_abs = torch.nan_to_num(g.abs(), nan=0.0, posinf=0.0).max().item()
            self.accumulation_scale = 1.0
            # Bound finite partial sums by H1*W1 contributions. A power-of-two
            # scale avoids intermediate FP32 overflow before cancellation.
            if max_abs > torch.finfo(torch.float32).max / (h1 * w1):
                self.accumulation_scale = 2.0 ** (-(h1 * w1 - 1).bit_length())
            g = g.to(torch.float32)
            if self.nchw:
                g = g.permute(0, 2, 3, 1)
            self.g = g.contiguous().reshape(self.n, h1 * w1, self.c)

            def axis_indices(source_size, destination_size, shift, offset):
                # Subtract offsets as Python integers before any floating-point
                # conversion. Integer quotient/remainder preserves exact zeros
                # and avoids cancellation at large equal crop offsets.
                if destination_size < 2:
                    step, denominator, base = 0, 1, 0
                elif half_pixel_centers:
                    step, denominator = 2 * source_size, 2 * destination_size
                    base = (2 * offset + 1) * source_size - (
                        2 * shift + 1
                    ) * destination_size
                elif align_corners:
                    step, denominator = source_size - 1, destination_size - 1
                    base = offset * step - shift * denominator
                else:
                    step, denominator = source_size, destination_size
                    base = offset * step - shift * denominator
                i = torch.arange(
                    destination_size, dtype=torch.int64, device=self.device
                )
                numerator = (base + i * step).clamp(0, (source_size - 1) * denominator)
                lower = torch.div(numerator, denominator, rounding_mode="floor")
                upper = (lower + 1).clamp(max=source_size - 1)
                fraction = (
                    torch.remainder(numerator, denominator).to(torch.float64)
                    / denominator
                )
                return lower, upper, (1.0 - fraction), fraction

            h_lower, h_upper, h_left, h_right = axis_indices(h0, h1, 0, 0)
            w_lower, w_upper, w_left, w_right = axis_indices(
                w0, w1, int(src_start_w), int(dst_start_w)
            )
            self.corners = []
            destination_positions = torch.arange(
                h1 * w1, dtype=torch.int64, device=self.device
            )
            for ih, wh, iw, ww in (
                (h_lower, h_left, w_lower, w_left),
                (h_lower, h_left, w_upper, w_right),
                (h_upper, h_right, w_lower, w_left),
                (h_upper, h_right, w_upper, w_right),
            ):
                weights = (wh[:, None] * ww[None, :]).reshape(-1)
                active = weights != 0
                source_indices = (ih[:, None] * w0 + iw[None, :]).reshape(-1)[active]
                destination_indices = destination_positions[active]
                self.corners.append(
                    (
                        source_indices,
                        destination_indices,
                        weights[active].to(torch.float32),
                    )
                )

        def __call__(self, grads, original_image, **kwargs):
            import torch

            # Exclude zero-weight edges from the graph entirely. Masking only
            # the forward result would still produce 0*Inf/NaN in backward.
            with torch.enable_grad():
                x = torch.zeros(
                    (self.n, self.h0 * self.w0, self.c),
                    dtype=torch.float32,
                    device=self.device,
                    requires_grad=True,
                )
                g = self.g * self.accumulation_scale
                samples = []
                upstream = []
                for source_indices, destination_indices, weights in self.corners:
                    samples.append(x[:, source_indices, :] * weights[None, :, None])
                    upstream.append(g[:, destination_indices, :])
                # Supply the upstream gradient directly: a scalar loss y*g
                # would unnecessarily multiply a zero forward value by Inf.
                gy = torch.autograd.grad(samples, x, grad_outputs=upstream)[0]
                if self.accumulation_scale != 1.0:
                    gy = gy / self.accumulation_scale
                gy = gy.reshape(self.n, self.h0, self.w0, self.c)
                if self.nchw:
                    gy = gy.permute(0, 3, 1, 2).contiguous()
                return [gy.to(self.out_dtype)]

    third_party = {"torch": ThirdPartyImpl}
