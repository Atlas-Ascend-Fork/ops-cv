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

import math
import numpy as np
import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


@register("executor_aclnn_ciou")
class aclnnCIoUExecutor(BaseApi):
    def init_by_input_data(self, input_data: InputDataset, with_output: bool = False):
        np.random.seed(42)
        bBoxes = input_data.kwargs["bBoxes"]
        gtBoxes = input_data.kwargs["gtBoxes"]
        dtype = input_data.kwargs["bBoxes"].dtype
        if len(input_data.kwargs["bBoxes"].shape) == 0:
            size = 0
        else:
            size = input_data.kwargs["bBoxes"].shape[1]
            torch.npu.synchronize()
            bBoxes[0] = torch.tensor(np.random.uniform(0, 50, size), dtype=dtype)
            bBoxes[1] = torch.tensor(np.random.uniform(0, 50, size), dtype=dtype)
            bBoxes[2] = torch.tensor(np.random.uniform(50, 100, size), dtype=dtype)
            bBoxes[3] = torch.tensor(np.random.uniform(50, 100, size), dtype=dtype)
            gtBoxes[0] = torch.tensor(np.random.uniform(0, 50, size), dtype=dtype)
            gtBoxes[1] = torch.tensor(np.random.uniform(0, 50, size), dtype=dtype)
            gtBoxes[2] = torch.tensor(np.random.uniform(50, 100, size), dtype=dtype)
            gtBoxes[3] = torch.tensor(np.random.uniform(50, 100, size), dtype=dtype)
        if self.device == "pyaclnn":
            input_data.kwargs["bBoxes"] = bBoxes.npu()
            input_data.kwargs["gtBoxes"] = gtBoxes.npu()
        else:
            input_data.kwargs["bBoxes"] = bBoxes.cpu()
            input_data.kwargs["gtBoxes"] = gtBoxes.cpu()
        torch.npu.synchronize()

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if len(input_data.kwargs["bBoxes"].shape) == 0:
            return torch.tensor([])
        return self.ciou(
            input_data.kwargs["bBoxes"],
            input_data.kwargs["gtBoxes"],
            input_data.kwargs["trans"],
            input_data.kwargs["isCross"],
            input_data.kwargs["mode"],
        )

    def ciou(self, bBoxes, gtBoxes, trans, isCross, mode):
        out_dtype = bBoxes.dtype
        if bBoxes.dtype != torch.float32:
            bBoxes = bBoxes.float()
            gtBoxes = gtBoxes.float()
        box1 = bBoxes.T
        box2 = gtBoxes.T
        if trans:
            (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
            w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
            b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
            b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
        else:
            b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
            b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + 1e-9
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + 1e-9
        s1, s2 = (w1 + 1e-16) * (h1 + 1e-16), (w2 + 1e-16) * (h2 + 1e-16)
        w_div_h1 = torch.clamp((w1 / (h1 + 1e-9)), max=10000)
        w_div_h2 = torch.clamp((w2 / (h2 + 1e-9)), max=10000)
        inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
            b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1) + 1e-9
        ).clamp_(0)
        cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
        ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
        c2 = cw**2 + ch**2 + 1e-16
        rho2 = (
            (b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2
        ) * 0.25
        atanSub = self.manual_atan(w_div_h2) - self.manual_atan(w_div_h1)
        v = (atanSub).pow(2) * (4 / math.pi**2)
        union = s1 + s2 - inter if mode == "iou" else s2
        iou = inter / union
        with torch.no_grad():
            alpha_eps = 1e-7 if out_dtype == torch.float16 else 1e-16
            alpha = v / (v - iou + 1 + alpha_eps)
        overlap = (iou - rho2 / c2 - (alpha * v)).T.contiguous()
        atanSub = atanSub.T.contiguous()
        if out_dtype != torch.float32:
            overlap = overlap.to(out_dtype)
            atanSub = atanSub.to(out_dtype)
        return overlap, atanSub

    def manual_atan(self, x):
        x_sub_one = ((x - 1) / (x + 1)).abs()
        return self.do_taylor(x).minimum(self.do_taylor(x_sub_one) + 0.78539816)

    def do_taylor(self, x):
        square_x = x**2
        res = 1.0 / 9
        for taylor_co in [-1.0 / 7, 1.0 / 5, -1.0 / 3, 1.0]:
            res = res * square_x + taylor_co
        res = res * x
        denominator = x * 0.41421356 + 1
        x2 = ((x - 0.41421356) / denominator).abs()
        square_x = x2**2
        res_new = 1.0 / 13
        for taylor_co in [-1.0 / 11, 1.0 / 9, -1.0 / 7, 1.0 / 5, -1.0 / 3, 1.0]:
            res_new = res_new * square_x + taylor_co
        res_new = res_new * x2 + 0.39269908
        return res.minimum(res_new)


@register("pycalnn_aclnn_ciou_abnormal")
class PyaclnnDivModApi(AclnnBaseApi):
    def get_format(self, input_data: InputDataset, index=None, name=None):
        if self.task_result.case_config.id == 2:
            return AclFormat.ACL_FORMAT_FRACTAL_NZ
        return AclFormat.ACL_FORMAT_ND
