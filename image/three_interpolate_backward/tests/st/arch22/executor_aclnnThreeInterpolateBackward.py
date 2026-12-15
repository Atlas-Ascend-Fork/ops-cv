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

"""three_interpolate_backward ATK executor

两个 @register 类:
  1. function_three_interpolate_backward  —— CPU 标杆 (纯 torch 实现)
  2. aclnn_function                         —— pyaclnn backend 自动调 aclnnThreeInterpolateBackward

设备差异 (见 docs/aclnnThreeInterpolateBackward.md):
  A2/A3:  grad_x、grad_y 必须 NCHW + 4D (b,c,n,1) / (b,c,m,1)
  950:    grad_x、grad_y 可以 ND  + 3D (b,c,n)   / (b,c,m)

本实现统一做 A2/A3 兼容的 NCHW + 4D 扩展，对 950 也有效（NCHW 是 ND 的超集）。

acl nn 调用签名:
  aclnnThreeInterpolateBackwardGetWorkspaceSize(
    aclTensor* grad_x,    // NCHW (b,c,n,1), fp16/fp32
    aclTensor* idx,       // ND    (b,n,3),   int32/int64
    aclTensor* weight,    // ND    (b,n,3),   fp16/fp32
    int        m,
    aclTensor* grad_y,    // NCHW (b,c,m,1), fp16/fp32
    ...
  )
"""

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


# ---------------------------------------------------------------------------
# CPU benchmark (shape 3D, 纯 torch 实现)
# ---------------------------------------------------------------------------


def _step_dtype(grad_x, weight):
    """还原 A2 kernel 实际使用的计算精度。

    ATK 单标杆模式会把 fp16 输入升成 fp32 传给标杆，此时数值仍是 fp16 可表示的；
    真正的 fp32 输入一般不满足这一点，据此区分两种情况。
    """
    for tensor in (grad_x, weight):
        if (
            tensor.is_floating_point()
            and not (tensor.to(torch.float16).to(tensor.dtype) == tensor).all()
        ):
            return tensor.dtype
    return torch.float16


def _three_interpolate_backward_compute(grad_x, idx, weight, m):
    """CPU 标杆：与 A2 kernel 逐步舍入语义一致的散射累加。

    A2 kernel 按 n 升序、每个 n 内 k=0..2 的顺序累加：乘积（Muls）落回输出
    dtype，再用 AtomicAdd 累加，每一步的中间结果都舍入回输出 dtype。
    因此 fp16 是 fp16 逐步舍入累加，而不是 fp32 累加后只舍入一次。
    注意：arch35 kernel 是 fp32 累加、k 外层 n 内层，与这里不同。
    """
    out_dtype = grad_x.dtype
    step_dtype = _step_dtype(grad_x, weight)
    gx = grad_x.to(dtype=step_dtype).contiguous()
    ix = idx.to(dtype=torch.long).contiguous()
    wt = weight.to(dtype=step_dtype).contiguous()
    gx_f, wt_f = gx.to(torch.float32), wt.to(torch.float32)

    m_int = int(m)
    b, c, n = int(gx.shape[0]), int(gx.shape[1]), int(gx.shape[2])

    acc = torch.zeros((b, c, m_int), dtype=step_dtype)
    if b == 0 or c == 0 or n == 0 or m_int == 0:
        return acc.to(dtype=out_dtype)

    for ni in range(n):
        for k in range(3):
            jf = ix[:, ni, k].view(b, 1, 1).expand(b, c, 1)
            prod = (gx_f[:, :, ni] * wt_f[:, ni, k].unsqueeze(1)).to(step_dtype)
            cur = acc.gather(2, jf)
            acc.scatter_(
                2,
                jf,
                (cur.to(torch.float32) + prod.to(torch.float32).unsqueeze(2)).to(
                    step_dtype
                ),
            )
    return acc.to(dtype=out_dtype)


@register("function_three_interpolate_backward")
class ThreeInterpolateBackwardCpuApi(BaseApi):
    """CPU benchmark implementation for single_bm accuracy."""

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        grad_x = input_data.kwargs["grad_x"]
        idx = input_data.kwargs["idx"]
        weight = input_data.kwargs["weight"]
        m = int(input_data.kwargs["m"])

        out = _three_interpolate_backward_compute(
            grad_x.cpu(),
            idx.cpu(),
            weight.cpu(),
            m,
        )
        return out


# ---------------------------------------------------------------------------
# ACLNN executor (pyaclnn backend 自动调用)
# ---------------------------------------------------------------------------


@register("aclnn_function")
class ThreeInterpolateBackwardAclnnApi(AclnnBaseApi):
    """ACLNN executor — 处理 A2/A3 设备的 NCHW+4D shape 要求。"""

    def init_by_input_data(self, input_data: InputDataset):
        """在 tensor 变成 aclTensor 之前做 shape 扩展:

        grad_x: (b,c,n) -> (b,c,n,1)  供 NCHW format
        grad_y output_info: (b,c,m) -> (b,c,m,1)
        idx/weight/m 不动
        """
        # 1. 扩展 grad_x shape
        gx = input_data.kwargs["grad_x"]
        if gx.dim() == 3:
            input_data.kwargs["grad_x"] = gx.unsqueeze(-1).contiguous()

        # 2. 扩展 output_info_list 里的 grad_y shape: (b,c,m) -> (b,c,m,1)
        #    同时清掉 stride，让 backend 走 torch.empty(shape) 自动推断
        if self.task_result.output_info_list is not None:
            out_list = self.task_result.output_info_list
            if not isinstance(out_list, list):
                out_list = [out_list]
            for oi in out_list:
                if oi.shape is not None and len(oi.shape) == 3:
                    oi.shape = list(oi.shape) + [1]
                    oi.stride = []  # 清掉旧 stride，避免 shape/stride 维度不匹配

        # 3. 继续默认流程 convert_input_data -> convert_output_data
        return super().init_by_input_data(input_data)

    def get_format(self, input_data: InputDataset, index=None, name=None):
        """指定 aclTensor 的 format:
        grad_x (input index=0)  -> NCHW
        idx    (input index=1)  -> ND
        weight (input index=2)  -> ND
        grad_y (output index=0, backend 会 +3 offset 来查) -> NCHW
        """
        if name == "grad_x":
            return AclFormat.ACL_FORMAT_NCHW
        if name == "grad_y":
            return AclFormat.ACL_FORMAT_NCHW

        # 按 index 兜底：backend 在 convert_input_data 时用 input index
        if index is not None and 0 <= index <= 2:
            # kwargs 顺序: grad_x(0), idx(1), weight(2)  (m 是 scalar 不走这里)
            return AclFormat.ACL_FORMAT_NCHW if index == 0 else AclFormat.ACL_FORMAT_ND

        # output 的 index 会被 backend 加 offset (len of input args = 3 + 1 scalar = 4)
        # 所以 grad_y output 在 get_format 里的 index = 4
        if index == 4:
            return AclFormat.ACL_FORMAT_NCHW

        return AclFormat.ACL_FORMAT_ND
