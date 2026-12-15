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

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset


def col2im2(
    data_col,
    height,
    width,
    kernel_h,
    kernel_w,
    pad_height,
    pad_width,
    stride_height,
    stride_width,
    dilation_height,
    dilation_width,
    height_col,
    width_col,
):
    batch = 1 if (len(data_col.shape) == 2) else data_col.shape[0]
    channel = int(data_col.shape[-2] / (kernel_h * kernel_w))
    data_im = np.zeros([batch * channel * height * width], dtype=np.float32)
    count = batch * channel * height * width
    data_col = data_col.reshape(-1)
    print("data_col.shape = ", data_col.shape)

    for index in range(count):
        valv = float(0.0)
        w_im = index % width + pad_width
        h_im = int(index / width) % height + pad_height
        c_im = int(index / (width * height))
        kernel_extent_w = (kernel_w - 1) * dilation_width + 1
        kernel_extent_h = (kernel_h - 1) * dilation_height + 1

        w_col_start = (
            0
            if (w_im < kernel_extent_w)
            else int((w_im - kernel_extent_w) / stride_width) + 1
        )
        w_col_end = min(int(w_im / stride_width) + 1, width_col)
        h_col_start = (
            0
            if (h_im < kernel_extent_h)
            else int((h_im - kernel_extent_h) / stride_height) + 1
        )
        h_col_end = min(int(h_im / stride_height) + 1, height_col)

        # w_col_start = (w_im < kernel_extent_w)
        #     ? 0
        #     : (w_im - kernel_extent_w) / stride_width + 1
        # w_col_end = ::min(w_im / stride_width + 1, width_col)
        # h_col_start = (h_im < kernel_extent_h)
        #     ? 0
        #     : (h_im - kernel_extent_h) / stride_height + 1
        # h_col_end = ::min(h_im / stride_height + 1, height_col)

        # TODO: use LCM of stride and dilation to avoid unnecessary loops
        # for (int64_t h_col = h_col_start; h_col < h_col_end; h_col += 1) {
        for h_col in range(h_col_start, h_col_end):
            # for (int64_t w_col = w_col_start; w_col < w_col_end; w_col += 1) {
            for w_col in range(w_col_start, w_col_end):
                h_k = h_im - h_col * stride_height
                w_k = w_im - w_col * stride_width
                if h_k % dilation_height == 0 and w_k % dilation_width == 0:
                    h_k = int(h_k / dilation_height)
                    w_k = int(w_k / dilation_width)
                    data_col_index = (
                        ((c_im * kernel_h + h_k) * kernel_w + w_k) * height_col + h_col
                    ) * width_col + w_col
                    valv += data_col[data_col_index]
        data_im[index] = valv

    return data_im


@register("ascend_aclnn_im2col_backward")
class MethodAclnnIm2colBackwardApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(MethodAclnnIm2colBackwardApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        self.gradOutput = input_data.kwargs["gradOutput"]
        self.inputSize = input_data.kwargs["outputSize"]
        self.kernelSize = input_data.kwargs["kernelSize"]
        self.dilation = input_data.kwargs["dilation"]
        self.padding = input_data.kwargs["padding"]
        self.stride = input_data.kwargs["stride"]

        fold = torch.nn.Fold(
            output_size=self.inputSize,
            kernel_size=self.kernelSize,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
        )
        output = fold(self.gradOutput)

        return output
