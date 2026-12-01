#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""RoiExtractor golden 参考实现（torch 核心计算，numpy 仅输入输出边界）。

语义（TIK 真值）。核心计算用 torch 小算子拼接
（对齐仓内 roi_align/deformable_roi_pool golden 规范）。禁用 torchvision.ops.roi_align 作 golden
（层级边界 +1e-6 与越界零贡献两处分歧）。

计算域：torch float64（中间量），输出转目标 dtype。输入输出边界 numpy↔torch 转换。
"""

import os

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch

ROI_MAX_LEVELS = 4
# 病态采样网格防护（镜像 kernel ROI_GRID_MAX/ROI_GRID_TOTAL_MAX，保持 golden 与实现一致）
ROI_GRID_MAX = 65535
ROI_GRID_TOTAL_MAX = 65535
SAMPLES_BUDGET = 100000000000


def roi_extractor(
    features,
    rois,
    finest_scale=56,
    roi_scale_factor=0.0,
    spatial_scale=(0.25, 0.125, 0.0625, 0.03125),
    pooled_height=7,
    pooled_width=7,
    sample_num=0,
    pool_mode="avg",
    aligned=True,
):
    """多级 FPN RoI 特征提取（TIK 语义），torch 核心计算。

    参数：
        features: list[np.ndarray]，L 个 [N, C, H_l, W_l]（逻辑 NCHW），各层 C/N 一致
        rois: np.ndarray，(N_roi, 5)=[batch,x0,y0,x1,y1] 或 (N_roi, 4)=[x0,y0,x1,y1]（batch≡0）
        其余为 8 属性（与 GE REG_OP 默认值一致）；roi_scale_factor 不参与计算

    返回：
        y: np.ndarray (N_roi, C, pooled_height, pooled_width)，dtype 同 features[0]
    """
    if pool_mode != "avg":
        raise ValueError("pool_mode only supports 'avg'")
    assert 1 <= len(features) <= ROI_MAX_LEVELS, "L ∈ [1,4]"
    L = len(features)
    ss = list(spatial_scale)
    assert len(ss) == L

    # numpy → torch 边界（f64 中间量）
    feats_t = [torch.from_numpy(np.ascontiguousarray(f)).double() for f in features]
    r = torch.from_numpy(np.ascontiguousarray(rois)).double()

    if r.shape[1] == 4:
        r = torch.cat([torch.zeros(r.shape[0], 1, dtype=torch.float64), r], dim=1)

    n_img, c = feats_t[0].shape[0], feats_t[0].shape[1]
    n_roi = r.shape[0]
    dt = features[0].dtype

    # batch 钳位 [0, N-1]
    bx = r[:, 0].clamp(0, n_img - 1).long()
    x0, y0, x1, y1 = r[:, 1], r[:, 2], r[:, 3], r[:, 4]

    off = 0.5 if aligned else 0.0

    # 层级分配（向量化）
    prod = ((x1 - x0) * (y1 - y0)).clamp(min=0)
    roi_size = prod.sqrt()
    thr = torch.tensor([2.0**k * finest_scale for k in range(L)], dtype=torch.float64)
    cnt = (roi_size.unsqueeze(1) > thr.unsqueeze(0)).sum(dim=1)
    lvl = (cnt - 1).clamp(0, L - 1).long()

    y = torch.zeros(n_roi, c, pooled_height, pooled_width, dtype=torch.float64)
    # 全局采样预算（镜像 kernel SAMPLES_BUDGET：单 bin 上限随输出规模收紧）
    total_out = n_roi * c * pooled_height * pooled_width
    grid_cap = (
        min(ROI_GRID_TOTAL_MAX, SAMPLES_BUDGET // total_out)
        if total_out > 0
        else ROI_GRID_TOTAL_MAX
    )
    grid_cap = max(grid_cap, 1)
    for lv in range(L):
        sel = (lvl == lv).nonzero(as_tuple=False).squeeze(1)
        if sel.numel() == 0:
            continue
        fm = feats_t[lv]
        if fm.shape[2] == 0 or fm.shape[3] == 0:
            continue
        bl = r[sel]
        bsel = bx[sel]
        h, w = fm.shape[2], fm.shape[3]
        s = ss[lv]

        # 坐标映射
        sx0 = bl[:, 1] * s - off
        sy0 = bl[:, 2] * s - off
        rw = ((bl[:, 3] - bl[:, 1]) * s).clamp(min=1.0)
        rh = ((bl[:, 4] - bl[:, 2]) * s).clamp(min=1.0)
        bw = rw / pooled_width
        bh = rh / pooled_height

        for pi in range(sel.numel()):
            k = int(sel[pi])
            if sample_num > 0:
                gw = gh = int(sample_num)
            else:
                gw = max(int(torch.ceil(bw[pi]).item()), 1)
                gh = max(int(torch.ceil(bh[pi]).item()), 1)
                # 病态网格截断（镜像 kernel ROI_GRID_MAX/ROI_GRID_TOTAL_MAX 规则）
                if gw > ROI_GRID_MAX:
                    gw = ROI_GRID_MAX
                if gh > ROI_GRID_MAX:
                    gh = ROI_GRID_MAX
            if gw * gh > ROI_GRID_TOTAL_MAX:
                gh = max(ROI_GRID_TOTAL_MAX // gw, 1)
            if gw * gh > grid_cap:
                gh = max(grid_cap // gw, 1)
            fm_b = fm[bsel[pi]]  # [C, H, W]

            for ph in range(pooled_height):
                for pw in range(pooled_width):
                    acc = torch.zeros(c, dtype=torch.float64)
                    for gy in range(gh):
                        for gx in range(gw):
                            sx = sx0[pi] + (pw + (gx + 0.5) / gw) * bw[pi]
                            sy = sy0[pi] + (ph + (gy + 0.5) / gh) * bh[pi]
                            sx = sx.clamp(0.0, float(w - 1))
                            sy = sy.clamp(0.0, float(h - 1))
                            ix, iy = int(sx), int(sy)
                            alpha = float(sx) - ix
                            beta = float(sy) - iy
                            ix1 = min(ix + 1, w - 1)
                            iy1 = min(iy + 1, h - 1)
                            v00 = fm_b[:, iy, ix]
                            v01 = fm_b[:, iy, ix1]
                            v10 = fm_b[:, iy1, ix]
                            v11 = fm_b[:, iy1, ix1]
                            val = (v00 * (1 - alpha) + v01 * alpha) * (1 - beta) + (
                                v10 * (1 - alpha) + v11 * alpha
                            ) * beta
                            acc += val
                    y[k, :, ph, pw] = acc / (gw * gh)

    # torch → numpy 边界（转目标 dtype）
    return y.numpy().astype(dt)


def make_inputs(
    rng,
    feat_shapes,
    n_roi,
    spatial_scale,
    roi_mode="domain",
    roi_cols=5,
    dtype=np.float32,
    target_levels=None,
    rois=None,
):
    """三层用例生成策略。numpy 输入端。

    roi_mode:
        domain  —— 域内定向随机：由 feature shape × spatial_scale 反推原图范围
        precise —— 调用方通过 rois 参数直接给定精确构造坐标
    """
    L = len(feat_shapes)
    ss = np.asarray(spatial_scale, dtype=np.float64)
    h0, w0 = feat_shapes[0][2], feat_shapes[0][3]
    img_h, img_w = h0 / ss[0], w0 / ss[0]

    feats = [rng.standard_normal(fs).astype(dtype) for fs in feat_shapes]
    if rois is None:
        fs56 = 56.0
        rois = np.zeros((n_roi, roi_cols), dtype=dtype)
        for i in range(n_roi):
            lvl = target_levels[i] if target_levels is not None else i % L
            lo, hi = (2.0**lvl) * fs56, (2.0 ** (lvl + 1)) * fs56
            target = np.sqrt(rng.uniform(lo * lo * 0.6, hi * hi * 0.98))
            aspect = rng.uniform(0.5, 2.0)
            rw = np.sqrt(target * target * aspect)
            rh = target * target / rw
            rw, rh = min(rw, img_w * 0.9), min(rh, img_h * 0.9)
            cx, cy = (
                rng.uniform(rw / 2, img_w - rw / 2),
                rng.uniform(rh / 2, img_h - rh / 2),
            )
            vals = [cx - rw / 2, cy - rh / 2, cx + rw / 2, cy + rh / 2]
            if roi_cols == 5:
                vals = [float(rng.integers(0, feat_shapes[0][0]))] + vals
            rois[i] = np.asarray(vals, dtype=np.float64).astype(dtype)
    return feats, np.asarray(rois, dtype=dtype)


if __name__ == "__main__":
    # CPU Golden 自测
    rng = np.random.default_rng(42)
    ss = (0.25, 0.125, 0.0625, 0.03125)
    shapes = [(2, 8, 64, 64), (2, 8, 32, 32), (2, 8, 16, 16), (2, 8, 8, 8)]

    feats, rois = make_inputs(rng, shapes, 16, ss, roi_mode="domain", roi_cols=5)
    y = roi_extractor(feats, rois)
    assert y.shape == (16, 8, 7, 7) and y.dtype == np.float32
    assert np.isfinite(y).all()
    print("[1] L0_001 域内随机 fp32: PASS, max|y| =", f"{np.abs(y).max():.4f}")

    feats4, rois4 = make_inputs(rng, shapes, 16, ss, roi_mode="domain", roi_cols=4)
    y4 = roi_extractor(feats4, rois4)
    assert y4.shape == (16, 8, 7, 7)
    print("[2] L0_003 末维4 batch≡0: PASS")

    feats1, rois1 = make_inputs(
        rng, [shapes[0]], 16, (0.25,), roi_mode="domain", roi_cols=5
    )
    y1 = roi_extractor(feats1, rois1, spatial_scale=(0.25,))
    assert y1.shape == (16, 8, 7, 7)
    print("[3] L0_005 单层退化: PASS")

    feats0, _ = make_inputs(rng, shapes, 1, ss)
    y0 = roi_extractor(feats0, np.zeros((0, 5), dtype=np.float32))
    assert y0.shape == (0, 8, 7, 7)
    print("[4] L0_006 N=0 空输出: PASS")

    feats16 = [np.full((2, 8, 64, 64), 60000.0, dtype=np.float16) for _ in range(4)]
    rois16 = np.array([[0.0, 10, 10, 100, 100]], dtype=np.float16)
    y16 = roi_extractor(feats16, rois16)
    assert np.all(y16 == np.float16(60000.0))
    print("[6] fp16 全 60000 凸性: PASS")

    print("\nGolden 自测 5/5 PASS")


# ---- TTK golden 插件适配层（--plugin tests/assets 即可用）----
__spec__ = {"RoiExtractor": "RoiExtractorTestSpec"}


class RoiExtractorTestSpec:
    """RoiExtractor TTK golden TestSpec（对齐 roi_align/deformable_roi_pool 结构）。

    golden 参数签名与 def.cpp 形参一致：* 前输入、* 后属性；返回 [y]。
    TTK 展平传参：args[0] = tuple(features 各层 ndarray)，args[1] = rois ndarray，
    args[2] = index（optional，忽略——legacy 非 310P 行为）。
    golden 收到 numpy（TTK），边界转 torch 计算，返回 numpy。
    """

    @staticmethod
    def golden(*args, **kwargs):
        attrs = {
            k: kwargs[k]
            for k in (
                "finest_scale",
                "roi_scale_factor",
                "spatial_scale",
                "pooled_height",
                "pooled_width",
                "sample_num",
                "pool_mode",
                "aligned",
            )
            if k in kwargs
        }
        feats = [np.asarray(a) for a in args[0]]
        r = np.asarray(args[1])
        out = roi_extractor(
            feats,
            r,
            attrs.get("finest_scale", 56),
            attrs.get("roi_scale_factor", 0.0),
            tuple(attrs.get("spatial_scale", (0.25, 0.125, 0.0625, 0.03125))),
            attrs.get("pooled_height", 7),
            attrs.get("pooled_width", 7),
            attrs.get("sample_num", 0),
            attrs.get("pool_mode", "avg"),
            attrs.get("aligned", True),
        )
        return [out]

    # 三方交叉校验（对齐仓内 ROIAlign golden 约定）
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
    }
