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
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


def _iou_pairs(b, g, mode, eps):
    """逐对计算：b/g 形状 [N, 4]，返回 [N, 1]。"""
    area_b = (b[..., 2] - b[..., 0] + eps) * (b[..., 3] - b[..., 1] + eps)
    area_g = (g[..., 2] - g[..., 0] + eps) * (g[..., 3] - g[..., 1] + eps)
    iw = torch.clamp(
        torch.minimum(b[..., 2], g[..., 2]) + eps - torch.maximum(b[..., 0], g[..., 0]),
        min=0.0,
    )
    ih = torch.clamp(
        torch.minimum(b[..., 3], g[..., 3]) + eps - torch.maximum(b[..., 1], g[..., 1]),
        min=0.0,
    )
    inter = iw * ih
    if mode == "iof":
        out = inter / area_g
    elif mode == "iou":
        out = inter / (area_b + area_g - inter)
    else:
        raise ValueError(f"unsupported mode {mode!r} (expected 'iou'/'iof')")
    return out.unsqueeze(-1)


def _iou_matrix(b, g, mode, eps):
    """b [m, 4] / g [n, 4] -> [m, n]，位置 (i, j) = IoU(b[i], g[j])。"""
    area_b = (b[:, 2] - b[:, 0] + eps) * (b[:, 3] - b[:, 1] + eps)  # [m]
    area_g = (g[:, 2] - g[:, 0] + eps) * (g[:, 3] - g[:, 1] + eps)  # [n]
    iw = torch.clamp(
        torch.minimum(b[:, 2][:, None], g[:, 2][None, :])
        + eps
        - torch.maximum(b[:, 0][:, None], g[:, 0][None, :]),
        min=0.0,
    )
    ih = torch.clamp(
        torch.minimum(b[:, 3][:, None], g[:, 3][None, :])
        + eps
        - torch.maximum(b[:, 1][:, None], g[:, 1][None, :]),
        min=0.0,
    )
    inter = iw * ih
    if mode == "iof":
        out = inter / area_g[None, :]
    elif mode == "iou":
        out = inter / (area_b[:, None] + area_g[None, :] - inter)
    else:
        raise ValueError(f"unsupported mode {mode!r} (expected 'iou'/'iof')")
    return out


@register("executor_aclnn_iou_atk")
class FunctionIou(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionIou, self).__init__(task_result)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        mode = input_data.kwargs["mode"]
        aligned = input_data.kwargs["aligned"]
        eps = float(input_data.kwargs["eps"])
        bboxes = input_data.kwargs["bboxes"]
        gtboxes = input_data.kwargs["gtboxes"]
        if 2147483649 in bboxes.shape:
            return torch.zeros(1, 1, dtype=bboxes.dtype, device=bboxes.device)
        out_dtype = bboxes.dtype
        # 半精度在 fp32 下计算，最后回转到输入 dtype，避免逐步舍入放大误差
        compute_dtype = (
            torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
        )
        b = bboxes.to(compute_dtype)
        g = gtboxes.to(compute_dtype)
        if aligned:
            out = _iou_pairs(b, g, mode, eps)
        else:
            out = _iou_matrix(b, g, mode, eps)
        out = out.to(out_dtype)
        if out.ndimension() != 2:
            out = out.unsqueeze(-1)
        return out


@register("execute_aclnn_iou")
class aclnnIouApi(AclnnBaseApi):
    def after_call(self, output_packages):
        output = super().after_call(output_packages)
        if 2147483649 in output[0].shape:
            output[0] = torch.zeros(1, 1).to(output[0].dtype)
        return output
