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

"""deformable_roi_pool 的 Torch CPU golden 与 MMCV GPU 三方标杆。"""

import torch


__spec__ = {
    "DeformableRoiPool": "DeformableRoiPoolKernelSpec",
    "deformable_roi_pool": "DeformableRoiPoolKernelSpec",
}

# 单个 (bins, channels) 中间张量的元素数上限，用于控制峰值内存。
_MAX_CHUNK_ELEMENTS = 1 << 22


def _adaptive_grid_size(bin_size):
    """将自适应采样网格转换为与 Kernel 一致的安全 int32 范围。"""
    usable = torch.isfinite(bin_size) & (bin_size > 0) & (bin_size <= 46340.0)
    return torch.where(usable, torch.ceil(bin_size), torch.zeros_like(bin_size)).to(
        dtype=torch.int64
    )


def _deformable_roi_pool_cpu_compute(
    x, rois, offset, spatial_scale, output_size, sampling_ratio, gamma
):
    """仅用 Torch 基础算子复现原 NumPy golden 的采样语义。

    输入与采样坐标按 fp32 计算；bin 内采样点归约按 fp64 累加再转回 fp32，
    以避免大值合法 fp32 输入时 fp32 累加器溢出为 inf（数学均值仍可表示）。

    按 (roi, pooled_h, pooled_w) 展平后的 bin 维度分块向量化；每个 bin 的采样点
    仍按原逐点顺序依次累加，与逐 bin 标量实现逐位一致。
    """
    output_dtype = x.dtype
    x_fp32 = x.to(device="cpu", dtype=torch.float32)
    rois_fp32 = rois.to(device="cpu", dtype=torch.float32)
    offset_fp32 = (
        None if offset is None else offset.to(device="cpu", dtype=torch.float32)
    )

    num_rois = int(rois_fp32.shape[0])
    batch_size, channels, height, width = map(int, x_fp32.shape)
    pooled_height = int(output_size[0])
    pooled_width = int(output_size[1])
    pooled_hw = pooled_height * pooled_width
    output_shape = (num_rois, channels, pooled_height, pooled_width)

    # 对齐原 golden：空 ROI 或 N=0 时直接返回与 x 同 dtype 的零 Tensor。
    if num_rois == 0 or batch_size == 0:
        return torch.zeros(output_shape, dtype=output_dtype, device="cpu")

    # 对齐原 golden V3/V4 防御：batch 索引与 ROI 坐标遇到 NaN/Inf 时置零。
    roi = rois_fp32[:, :5]
    roi = torch.where(torch.isfinite(roi), roi, torch.zeros_like(roi))

    # 截断取整后夹紧到 [0, N-1]；先限幅再转 int64，避免溢出。
    batch_index = (
        roi[:, 0].clamp(-9.0e18, 9.0e18).to(dtype=torch.int64).clamp_(0, batch_size - 1)
    )

    roi_start_w = roi[:, 1] * spatial_scale - 0.5
    roi_start_h = roi[:, 2] * spatial_scale - 0.5
    roi_end_w = roi[:, 3] * spatial_scale - 0.5
    roi_end_h = roi[:, 4] * spatial_scale - 0.5
    roi_width = roi_end_w - roi_start_w
    roi_height = roi_end_h - roi_start_h

    bin_size_h = roi_height / pooled_height
    bin_size_w = roi_width / pooled_width

    if sampling_ratio > 0:
        grid_h_count = torch.full((num_rois,), int(sampling_ratio), dtype=torch.int64)
        grid_w_count = grid_h_count
    else:
        grid_h_count = _adaptive_grid_size(bin_size_h)
        grid_w_count = _adaptive_grid_size(bin_size_w)

    grid_h = torch.where(
        grid_h_count > 0, bin_size_h / grid_h_count.to(dtype=torch.float32), 0.0
    )
    grid_w = torch.where(
        grid_w_count > 0, bin_size_w / grid_w_count.to(dtype=torch.float32), 0.0
    )
    samples_per_roi = grid_h_count * grid_w_count
    count = samples_per_roi.clamp(min=1).to(dtype=torch.float64)

    result = torch.zeros(output_shape, dtype=torch.float32, device="cpu")
    result_view = result.view(num_rois, channels, pooled_hw)
    x_flat = x_fp32.reshape(-1)
    channel_index = torch.arange(channels, dtype=torch.int64)
    offset_flat = (
        None if offset_fp32 is None else offset_fp32.reshape(num_rois, 2, pooled_hw)
    )

    total_bins = num_rois * pooled_hw
    bins_per_chunk = max(1, _MAX_CHUNK_ELEMENTS // max(channels, 1))
    for chunk_start in range(0, total_bins, bins_per_chunk):
        chunk_end = min(chunk_start + bins_per_chunk, total_bins)
        bin_index = torch.arange(chunk_start, chunk_end, dtype=torch.int64)
        roi_index = torch.div(bin_index, pooled_hw, rounding_mode="floor")
        pooled_index = bin_index - roi_index * pooled_hw
        pooled_h_index = torch.div(pooled_index, pooled_width, rounding_mode="floor")
        pooled_w_index = pooled_index - pooled_h_index * pooled_width

        bin_start_h = (
            roi_start_h[roi_index]
            + pooled_h_index.to(dtype=torch.float32) * bin_size_h[roi_index]
        )
        bin_start_w = (
            roi_start_w[roi_index]
            + pooled_w_index.to(dtype=torch.float32) * bin_size_w[roi_index]
        )

        if offset_flat is not None:
            # 对齐原 golden V4 防御：offset 的 NaN/Inf 置零后再采样。
            offset_w = offset_flat[roi_index, 0, pooled_index]
            offset_h = offset_flat[roi_index, 1, pooled_index]
            offset_w = torch.where(
                torch.isfinite(offset_w), offset_w, torch.zeros_like(offset_w)
            )
            offset_h = torch.where(
                torch.isfinite(offset_h), offset_h, torch.zeros_like(offset_h)
            )
            bin_start_w = bin_start_w + (offset_w * gamma) * roi_width[roi_index]
            bin_start_h = bin_start_h + (offset_h * gamma) * roi_height[roi_index]

        samples_per_bin = samples_per_roi[roi_index]
        value = torch.zeros((chunk_end - chunk_start, channels), dtype=torch.float64)
        max_samples = int(samples_per_bin.max())
        if max_samples > 0:
            grid_w_count_bin = grid_w_count[roi_index]
            grid_h_bin = grid_h[roi_index]
            grid_w_bin = grid_w[roi_index]
            for sample_index in range(max_samples):
                active = samples_per_bin > sample_index
                sample_bin = active.nonzero(as_tuple=True)[0]
                sample_h = sample_index // grid_w_count_bin[sample_bin]
                sample_w = sample_index - sample_h * grid_w_count_bin[sample_bin]
                raw_y = (
                    bin_start_h[sample_bin]
                    + (sample_h.to(dtype=torch.float32) + 0.5) * grid_h_bin[sample_bin]
                )
                raw_x = (
                    bin_start_w[sample_bin]
                    + (sample_w.to(dtype=torch.float32) + 0.5) * grid_w_bin[sample_bin]
                )
                valid = (
                    torch.isfinite(raw_y)
                    & (raw_y >= -1.0)
                    & (raw_y <= height)
                    & torch.isfinite(raw_x)
                    & (raw_x >= -1.0)
                    & (raw_x <= width)
                )
                sample_bin = sample_bin[valid]
                if sample_bin.numel() == 0:
                    continue
                raw_y = raw_y[valid]
                raw_x = raw_x[valid]

                y_clip = torch.clamp(raw_y, min=0.0)
                x_clip = torch.clamp(raw_x, min=0.0)
                y_low = torch.clamp(
                    torch.floor(y_clip).to(dtype=torch.int64), max=height - 1
                )
                x_low = torch.clamp(
                    torch.floor(x_clip).to(dtype=torch.int64), max=width - 1
                )
                y_high = torch.clamp(y_low + 1, max=height - 1)
                x_high = torch.clamp(x_low + 1, max=width - 1)
                y_clip = torch.clamp(y_clip, max=float(height - 1))
                x_clip = torch.clamp(x_clip, max=float(width - 1))

                ly = y_clip - y_low
                lx = x_clip - x_low
                hy = 1.0 - ly
                hx = 1.0 - lx
                weight1 = (hy * hx).to(dtype=torch.float64)[:, None]
                weight2 = (hy * lx).to(dtype=torch.float64)[:, None]
                weight3 = (ly * hx).to(dtype=torch.float64)[:, None]
                weight4 = (ly * lx).to(dtype=torch.float64)[:, None]

                feature_base = (
                    batch_index[roi_index[sample_bin]][:, None] * channels
                    + channel_index
                ) * (height * width)
                row_low = y_low[:, None] * width
                row_high = y_high[:, None] * width
                col_low = x_low[:, None]
                col_high = x_high[:, None]
                sample = (
                    weight1
                    * x_flat[feature_base + row_low + col_low].to(dtype=torch.float64)
                    + weight2
                    * x_flat[feature_base + row_low + col_high].to(dtype=torch.float64)
                    + weight3
                    * x_flat[feature_base + row_high + col_low].to(dtype=torch.float64)
                    + weight4
                    * x_flat[feature_base + row_high + col_high].to(dtype=torch.float64)
                )
                value.index_put_((sample_bin,), sample, accumulate=True)

        result_view[roi_index, :, pooled_index] = (
            value / count[roi_index][:, None]
        ).to(dtype=torch.float32)

    return result.to(dtype=output_dtype)


class DeformableRoiPoolKernelSpec:
    """deformable_roi_pool 的 Kernel/GEIR TestSpec。"""

    @staticmethod
    def golden(
        x,
        rois,
        offset=None,
        *,
        spatial_scale=1.0,
        output_size=None,
        sampling_ratio=0,
        gamma=0.1,
        **kwargs,
    ):
        """CPU 真值：numpy 边界转换，计算过程仅使用 Torch 基础小算子。"""
        del kwargs
        if output_size is None:
            raise ValueError("output_size is required for deformable_roi_pool")

        x_tensor = torch.from_numpy(x)
        rois_tensor = torch.from_numpy(rois)
        offset_tensor = None if offset is None else torch.from_numpy(offset)
        result = _deformable_roi_pool_cpu_compute(
            x_tensor,
            rois_tensor,
            offset_tensor,
            spatial_scale,
            output_size,
            sampling_ratio,
            gamma,
        )
        return [result.numpy()]

    class ThirdPartyImpl:
        """GPU 竞品标杆：使用 MMCV 的同名 deform_roi_pool 实现。"""

        def __init__(self, **kwargs):
            if kwargs.get("output_size") is None:
                raise ValueError("output_size is required for deformable_roi_pool")

            x = kwargs["x"]
            rois = kwargs["rois"]
            offset = kwargs.get("offset")
            requested_device = kwargs.get("device")

            if torch.is_tensor(x):
                x_tensor = x
                device = x.device
            else:
                if requested_device is None:
                    requested_device = "cuda" if torch.cuda.is_available() else "cpu"
                device = torch.device(requested_device)
                x_tensor = torch.as_tensor(x, device=device)

            # 以 x 所在设备为准，Torch 输入保持原 device；numpy 输入可由 device 指定。
            self.device = x_tensor.device
            self.output_dtype = x_tensor.dtype
            self.x = x_tensor.to(dtype=torch.float32)
            self.rois = torch.as_tensor(rois, device=self.device).to(torch.float32)
            self.offset = (
                None
                if offset is None
                else torch.as_tensor(offset, device=self.device).to(torch.float32)
            )

            # 对齐 Kernel 与 CPU golden 的防御口径：fp16 用例声明范围超出 65504 时
            # TTK 生成数据会溢出为 ±inf，而 MMCV 竞品对非有限 rois/offset 是未定义
            # 行为（自适应网格 static_cast<int>(ceilf(inf)) 饱和为 INT32_MAX 导致
            # 采样死循环；batch 索引 inf 转 int 后越界读），下发前统一消毒。
            finite_rois = torch.isfinite(self.rois)
            if not bool(finite_rois.all()):
                self.rois = torch.where(
                    finite_rois, self.rois, torch.zeros_like(self.rois)
                )
            batch_size = int(self.x.shape[0])
            if self.rois.shape[0] > 0 and batch_size > 0:
                batch_index = (
                    self.rois[:, 0]
                    .clamp(-9.0e18, 9.0e18)
                    .to(dtype=torch.int64)
                    .clamp_(0, batch_size - 1)
                    .to(dtype=torch.float32)
                )
                self.rois = torch.cat(
                    [batch_index.unsqueeze(1), self.rois[:, 1:]], dim=1
                )
            if self.offset is not None:
                finite_offset = torch.isfinite(self.offset)
                if not bool(finite_offset.all()):
                    self.offset = torch.where(
                        finite_offset, self.offset, torch.zeros_like(self.offset)
                    )
            self.output_size = (
                int(kwargs["output_size"][0]),
                int(kwargs["output_size"][1]),
            )
            self.spatial_scale = float(kwargs.get("spatial_scale", 1.0))
            self.sampling_ratio = int(kwargs.get("sampling_ratio", 0))
            self.gamma = float(kwargs.get("gamma", 0.1))

        def __call__(self, x=None, rois=None, offset=None, **kwargs):
            """直接执行 MMCV 竞品；设备不受支持时明确报错且不回退。"""
            del x, rois, offset, kwargs
            if self.device.type == "cpu":
                raise RuntimeError(
                    "MMCV deform_roi_pool third-party golden requires a supported "
                    "accelerator device; CPU fallback is intentionally disabled"
                )

            # 对齐原 golden 的空 ROI/N 防御，同时保持输出 dtype/device。
            if self.rois.shape[0] == 0 or self.x.shape[0] == 0:
                return [
                    torch.zeros(
                        (
                            int(self.rois.shape[0]),
                            int(self.x.shape[1]),
                            self.output_size[0],
                            self.output_size[1],
                        ),
                        dtype=self.output_dtype,
                        device=self.device,
                    )
                ]

            # 延迟导入，避免 CPU golden 进程被 MMCV GPU 扩展的装载条件影响。
            from mmcv.ops import deform_roi_pool as mmcv_deform_roi_pool

            result = mmcv_deform_roi_pool(
                self.x,
                self.rois,
                self.offset,
                self.output_size,
                self.spatial_scale,
                self.sampling_ratio,
                self.gamma,
            )
            return [result.to(dtype=self.output_dtype)]

    # 注册名说明：TTK 的 XPU provider 解析按 "torch" 过滤（spec=["mmcv"] 会报
    # "XPU resolve failed: no provider after filter"），因此三方实现以 "torch"
    # 名义注册，内部仍调用 MMCV 的 deform_roi_pool 作为竞品标杆。
    third_party = {"torch": ThirdPartyImpl}

    # 比较标准说明：远端已安装 mmcv 且具备可用 endpoint，按 TTK 官方标准
    # cross_check 与第三方参考完成数值交叉比对（L1 为三比值通用预设档）。
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }
