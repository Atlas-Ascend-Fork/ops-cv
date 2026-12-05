#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.
# You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""stack_group_points 在 kernel/GEIR 测试路径下的 golden 编写。

Kernel/GEIR 的 golden 收到 numpy.ndarray，直接以 numpy 向量化原语拼接计算，
特征值原 dtype 进出、零 cast 纯位搬运。
stack_group_points 是点云特征分组算子，无直接同接口的框架 API，oracle 由
numpy.cumsum + searchsorted + gather 拼接实现。

取数合法域与设备 kernel 逐条对齐：
- 合法位置须同时满足 batch 局部双检查 0 <= cin < features_batch_cnt[bs_idx]
  与全局行号 fstart + cin ∈ [0, N)；
- 非法位置（负索引 / 越界索引）保持输出的零值，不报错。
"""

__spec__ = {
    "stack_group_points": "StackGroupPointsKernelSpec",
    "StackGroupPoints": "StackGroupPointsKernelSpec",
}

import numpy as np

_TOLERANCE = {
    "float16": {"standard": "binary_equal"},
    "float32": {"standard": "binary_equal"},
}


class StackGroupPointsKernelSpec:
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray

    用 numpy.cumsum + searchsorted + fancy indexing 向量化实现，
    特征值零 cast 原样搬运。

    tolerance: 搬运类算子，特征值原样复制无精度损失，输出值域为输入值
    子集并上零，全 dtype binary_equal 逐位比对。
    """

    tolerance = _TOLERANCE

    def golden(features, features_batch_cnt, indices, indices_batch_cnt, **kwargs):
        # 计数升 int64：kernel 批扫描以 int64 前缀累加计数，numpy cumsum
        # 沿用输入 dtype，故必须显式升宽后再累加
        fbc = features_batch_cnt.astype(np.int64)
        ibc = indices_batch_cnt.astype(np.int64)

        N, C = features.shape
        M, nsample = indices.shape
        B = ibc.shape[0]

        output = np.zeros((M, C, nsample), dtype=features.dtype)
        if M == 0 or C == 0 or nsample == 0 or B == 0 or fbc.shape[0] == 0 or N == 0:
            return [output]

        # 批次归属：searchsorted right 语义 + 上界钳位 B-1，非负计数域上与
        # kernel 的线性扫描逐位一致
        ibc_cumsum = np.cumsum(ibc)
        bs_idx = np.searchsorted(ibc_cumsum, np.arange(M, dtype=np.int64), side="right")
        bs_idx = np.minimum(bs_idx, B - 1)

        fbc_padded = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(fbc)))
        fbs = fbc_padded[bs_idx][:, None, None]
        fbcnt = fbc[bs_idx][:, None, None]

        # cin 提升至 int64 再做索引算术：kernel 以 static_cast<int64_t>(cin) 计算
        # fs_idx（stack_group_points.h），int32 乘 C 会回绕出假合法索引
        cin = indices.astype(np.int64)[:, None, :]
        c_idx = np.arange(C, dtype=np.int64)[None, :, None]
        in_idx = cin * C + c_idx

        feat_len = N * C

        # 合法域 = kernel 双重判定: batch 局部双检查 0 <= cin < 本 batch 容量
        # （c_idx ∈ [0, C) 与 cin 单调对应，故 in_idx >= 0 等价 cin >= 0，
        #   in_idx < fbcnt * C 等价 cin < fbcnt）
        mask = (in_idx >= 0) & (in_idx < fbcnt * C)
        # 且全局行号 fstart + cin ∈ [0, N)（fs_idx 逐元素落在 [0, feat_len) 内）
        fs_idx = in_idx + fbs * C
        mask = mask & (fs_idx >= 0) & (fs_idx < feat_len)

        gathered = features.reshape(-1)[np.clip(fs_idx, 0, feat_len - 1)]

        out_flat = output.reshape(-1)
        m_flat = mask.reshape(-1)
        out_flat[m_flat] = gathered.reshape(-1)[m_flat]

        return [output]

    class MMCVThirdPartyImpl:
        """三方标杆实现 — torch vendor（mmcv GroupingOperation stacked 分支）。

        真竞品 API 调用：mmcv.ops.group_points.grouping_operation(
        features, indices, features_batch_cnt, indices_batch_cnt)，即
        GroupingOperation.forward 的 stacked 分支（mmcv>=1.7.0，编译扩展
        stack_group_points_forward），输出 (M, C, nsample)、dtype 与
        features 一致，合法索引域与 op 语义逐位一致。

        __init__: 预计算 batch 归属、各 batch 起点/容量、合法域 mask 与
        安全索引（非法位 clamp 进本 batch 合法域——扩展 kernel 无负/越界
        索引边界语义，直接传入会触发非法访存）。
        __call__: 特征保持原 dtype（含 fp16）直接调用扩展，计数/索引
        统一 int32（mmcv 断言 features_batch_cnt/indices_batch_cnt 为
        torch.int，int64 计数变体 cast 落回支持域，数值不变），真 mmcv
        调用后以合法域 mask 将非法位置还原为零（where 选择语义，合法位
        bit 级原样、非法位 +0.0）。
        """

        def __init__(
            self, features, features_batch_cnt, indices, indices_batch_cnt, **kwargs
        ):
            import torch

            self.N, self.C = features.shape
            self.M, self.nsample = indices.shape
            self.B = indices_batch_cnt.shape[0]

            self.skip = (
                self.M == 0
                or self.C == 0
                or self.nsample == 0
                or self.B == 0
                or features_batch_cnt.shape[0] == 0
                or self.N == 0
            )
            if self.skip:
                return

            device = features.device

            # 计数升 int64 做前缀累加（kernel 批扫描 int64 pitch 对齐；
            # mmcv int32 断言在调用前桥接）
            ibc_cumsum = torch.cumsum(indices_batch_cnt.to(torch.int64), dim=0)
            pt = torch.arange(self.M, dtype=torch.int64, device=device)
            bs_idx = torch.clamp(
                torch.searchsorted(ibc_cumsum, pt, right=True), max=self.B - 1
            )

            fbc_cumsum = torch.cumsum(features_batch_cnt.to(torch.int64), dim=0)
            fbc_padded = torch.cat(
                [torch.zeros(1, dtype=torch.int64, device=device), fbc_cumsum]
            )
            self.fbs = fbc_padded[bs_idx]
            self.fcnt = features_batch_cnt.to(torch.int64)[bs_idx]

            # 合法域 = kernel 双重判定: 0 <= cin < 本 batch 容量 且
            # 全局行号 fstart + cin 落在 [0, N)
            cin = indices.to(torch.int64)
            self.mask = (
                (cin >= 0)
                & (cin < self.fcnt[:, None])
                & (self.fbs[:, None] + cin >= 0)
                & (self.fbs[:, None] + cin < self.N)
            )
            # 安全索引: 非法位 clamp 进 [0, min(容量-1, N-fstart)]——
            # 上界取容量与全局行号双约束的紧者, 保证 fstart + safe <= N
            # (空 batch / 计数契约漂移时由补零行承接)
            cap = torch.minimum(self.fcnt - 1, self.N - self.fbs)[:, None]
            safe = torch.maximum(cin, torch.zeros_like(cin))
            self.safe_idx = torch.minimum(safe, cap.clamp(min=0)).to(torch.int32)

        def __call__(
            self, features, features_batch_cnt, indices, indices_batch_cnt, **kwargs
        ):
            import torch

            from mmcv.ops.group_points import grouping_operation

            if self.skip:
                return [
                    features.new_zeros(
                        (self.M, self.C, self.nsample), dtype=features.dtype
                    )
                ]

            # 特征保持原 dtype 直接调用；补一行零: fstart + safe 最大可及 N
            # （空尾 batch / count 漂移）, pad row 承接该读并保持零值语义
            feat = torch.cat([features, features.new_zeros(1, self.C)])

            out = grouping_operation(
                feat,
                self.safe_idx,
                features_batch_cnt.to(torch.int32),
                indices_batch_cnt.to(torch.int32),
            )

            # 非法位还原零填充: where 选择语义, 合法位 bit 级原样
            out = torch.where(self.mask.unsqueeze(1), out, out.new_zeros(()))
            return [out]

    third_party = {"torch": MMCVThirdPartyImpl}
