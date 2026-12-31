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
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset


def calc_expect_func(
    grad, x, rois, argmax, pooledH, pooledW, spatial_scale_h, spatial_scale_w
):
    x_shape = x.shape
    y = np.zeros(x_shape).astype(np.float32)
    roi_shape = rois.shape
    grad_value = grad
    rois_value = rois
    argmax_value = argmax
    output_type = grad_value.dtype
    grad_value = grad_value.astype(np.float32)
    rois_value = rois_value.astype(np.float32)

    for n in range(roi_shape[0]):
        for c in range(x_shape[1]):
            for ph in range(pooledH):
                for pw in range(pooledW):
                    grad_idx_value = grad_value[n][c][ph][pw]
                    idx = argmax_value[n][c][ph][pw]
                    if idx == -1:
                        continue
                    idx_0 = int(idx // x_shape[3])
                    idx_1 = int(idx % x_shape[3])
                    batch_idx = rois_value[n][0].astype(np.int32)
                    # print("==========================y.shape",y.shape)
                    # print("========================y[batch_idx][c][idx_0][idx_1]===",batch_idx,c,idx_0,idx_1)
                    # print("grad_idx_value=============",grad_idx_value)
                    y[batch_idx][c][idx_0][idx_1] += grad_idx_value
    return y.astype(output_type)


@register("ascend_aclnn_roi_pooling_grad_with_arg_max")
class MethodAclnnRoiPoolingGradWithArgMaxApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        OpsDataset.seed_everything()
        self.gradOutput = input_data.kwargs["gradOutput"]
        self.x = input_data.kwargs["gradInputRef"]
        self.rois = input_data.kwargs["rois"]
        self.argmax = input_data.kwargs["argmax"]
        self.pooledH = input_data.kwargs["pooledH"]
        self.pooledW = input_data.kwargs["pooledW"]
        self.spatialScale = input_data.kwargs["spatialScale"]

        output = calc_expect_func(
            self.gradOutput.numpy(),
            self.x.numpy(),
            self.rois.numpy(),
            self.argmax.numpy(),
            self.pooledH,
            self.pooledW,
            self.spatialScale,
            self.spatialScale,
        )
        output = torch.tensor(output)

        return output.to(self.gradOutput.dtype)


@register("aclnn_roi_pooling_grad_with_arg_max")
class RoiPoolingGradWithArgMaxAclnnApi(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        input_args.pop()
        output_packages[:] = [input_args[1]]

        return input_args, output_packages

    def after_call(self, output_packages):
        return super().after_call(output_packages)
