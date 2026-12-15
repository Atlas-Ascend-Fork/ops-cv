#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
import numpy as np
from functools import reduce

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset


def _normalize_rois_tensor(
    x_tensor: torch.Tensor, rois_tensor: torch.Tensor
) -> torch.Tensor:
    """
    只做“最小必要修正”，不要在 executor 里过度改写 ROI 语义。

    这里仅做：
    1. batch_id -> floor 后 clip 到 [0, N-1]
    2. x1/y1/x2/y2 -> clamp 到 >= 0
    """
    if rois_tensor.ndim != 2 or rois_tensor.shape[1] != 5:
        return rois_tensor

    n = int(x_tensor.shape[0])

    fixed_rois = rois_tensor.clone()
    fixed_rois[:, 0] = torch.floor(fixed_rois[:, 0]).clamp(0, n - 1)
    fixed_rois[:, 1:] = torch.clamp(fixed_rois[:, 1:], min=0)

    return fixed_rois.to(dtype=rois_tensor.dtype)


def _calc_max_num_func(
    bin_y1, bin_y2, bin_x1, bin_x2, width, offset_input, max_val, max_idx
):
    for h in range(int(bin_y1), int(bin_y2)):
        for w in range(int(bin_x1), int(bin_x2)):
            offset = h * width + w
            if offset_input[offset] > max_val:
                max_val = offset_input[offset]
                max_idx = offset
    return max_val, max_idx


def _calc_expect_func(x, rois, pooled_h, pooled_w, spatial_scale_h, spatial_scale_w):
    """
    正向 golden：
    x: [N, C, H, W]
    rois: [num_rois, 5] each row = [batch_idx, x1, y1, x2, y2]
    output y/argmax shape = [num_rois, C, pooled_h, pooled_w]
    """
    feature_map_dtype = x.dtype
    fm_shape = x.shape
    roi_shape = rois.shape
    channels = fm_shape[1]
    height = fm_shape[2]
    width = fm_shape[3]

    res_shape = [roi_shape[0], channels, pooled_h, pooled_w]
    number = reduce(lambda a, b: a * b, res_shape)
    res = np.zeros([number], dtype=feature_map_dtype)
    res_idx = np.full([number], -1, dtype=np.int32)

    feature_map = x.reshape(-1)
    index = 0

    for n in range(roi_shape[0]):
        roi_batch_idx = rois[n, 0]
        roi_start_w = rois[n, 1] * spatial_scale_w
        roi_start_h = rois[n, 2] * spatial_scale_h
        roi_end_w = (rois[n, 3] + 1) * spatial_scale_w
        roi_end_h = (rois[n, 4] + 1) * spatial_scale_h
        roi_width = roi_end_w - roi_start_w
        roi_height = roi_end_h - roi_start_h

        for c in range(channels):
            for ph in range(pooled_h):
                for pw in range(pooled_w):
                    if roi_width <= 0 or roi_height <= 0:
                        res[index] = 0
                        res_idx[index] = -1
                        index += 1
                        continue

                    bin_size_w = roi_width / pooled_w
                    bin_size_h = roi_height / pooled_h

                    bin_x1 = np.floor(pw * bin_size_w + roi_start_w)
                    bin_y1 = np.floor(ph * bin_size_h + roi_start_h)
                    bin_x2 = np.ceil((pw + 1) * bin_size_w + roi_start_w)
                    bin_y2 = np.ceil((ph + 1) * bin_size_h + roi_start_h)

                    bin_x1 = min(max(bin_x1, 0), width)
                    bin_y1 = min(max(bin_y1, 0), height)
                    bin_x2 = min(max(bin_x2, 0), width)
                    bin_y2 = min(max(bin_y2, 0), height)

                    fm_batch = int(roi_batch_idx)
                    if fm_batch < 0 or fm_batch >= fm_shape[0]:
                        res[index] = 0
                        res_idx[index] = -1
                        index += 1
                        continue

                    if bin_x1 >= bin_x2 or bin_y1 >= bin_y2:
                        res[index] = 0
                        res_idx[index] = -1
                        index += 1
                        continue

                    offset_input = feature_map[
                        (fm_batch * channels + c) * height * width :
                    ]
                    max_val = float("-inf")
                    max_idx = -1
                    max_val, max_idx = _calc_max_num_func(
                        bin_y1,
                        bin_y2,
                        bin_x1,
                        bin_x2,
                        width,
                        offset_input,
                        max_val,
                        max_idx,
                    )
                    res[index] = max_val
                    res_idx[index] = max_idx
                    index += 1

    res = res.reshape(res_shape)
    res_idx = res_idx.reshape(res_shape)
    return res, res_idx


@register("executor_aclnn_roi_pooling_with_arg_max")
class MethodAclnnRoiPoolingWithArgMaxApi(BaseApi):
    """
    golden executor。
    这里会先规范化 rois，再计算 golden。
    """

    def __init__(self, task_result: TaskResult):
        super(MethodAclnnRoiPoolingWithArgMaxApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["x"]
        rois = input_data.kwargs["rois"]
        pooled_h = input_data.kwargs["pooled_h"]
        pooled_w = input_data.kwargs["pooled_w"]
        spatial_scale_h = input_data.kwargs["spatial_scale_h"]
        spatial_scale_w = input_data.kwargs["spatial_scale_w"]

        fixed_rois = _normalize_rois_tensor(x, rois)

        x_np = x.detach().cpu().numpy()
        rois_np = fixed_rois.detach().cpu().numpy()

        # print("[golden] x.shape=", tuple(x.shape), "x.dtype=", x.dtype)
        # print("[golden] rois(before)=", rois.detach().cpu())
        # print("[golden] rois(after)=", fixed_rois.detach().cpu())
        # print("[golden] pooled_h=", pooled_h, "pooled_w=", pooled_w,
        #       "spatial_scale_h=", spatial_scale_h, "spatial_scale_w=", spatial_scale_w)

        expect_y, expect_argmax = _calc_expect_func(
            x_np, rois_np, pooled_h, pooled_w, spatial_scale_h, spatial_scale_w
        )

        dtype_x = torch.float32 if x_np.dtype == np.float32 else torch.float16
        y_t = torch.from_numpy(expect_y).to(dtype_x)
        argmax_t = torch.from_numpy(expect_argmax).to(torch.int32)
        return y_t, argmax_t


@register("aclnn_roi_pooling_with_arg_max")
class RoiPoolingWithArgMaxAclnnApi(AclnnBaseApi):
    """
    真实 aclnn 两段式执行。
    参考反向写法，在 init_by_input_data 里直接改写 input_data.kwargs['rois']，
    这样后续 workspace 计算和真实 aclnn 调用都会使用修正后的 rois。
    """

    def init_by_input_data(self, input_data: InputDataset):
        x = input_data.kwargs["x"]
        rois = input_data.kwargs["rois"]

        fixed_rois = _normalize_rois_tensor(x, rois)
        input_data.kwargs["rois"] = fixed_rois
        torch.npu.synchronize()
        # print("[aclnn] x.shape=", tuple(x.shape), "x.dtype=", x.dtype)
        # print("[aclnn] rois(before)=", rois.detach().cpu())
        # print("[aclnn] rois(after)=", fixed_rois.detach().cpu())
        # print("[aclnn] pooled_h=", input_data.kwargs.get("pooled_h"),
        #       "pooled_w=", input_data.kwargs.get("pooled_w"),
        #       "spatial_scale_h=", input_data.kwargs.get("spatial_scale_h"),
        #       "spatial_scale_w=", input_data.kwargs.get("spatial_scale_w"))

        input_args, output_packages = super().init_by_input_data(input_data)
        return input_args, output_packages
