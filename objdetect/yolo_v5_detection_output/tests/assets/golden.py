#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""YoloV5DetectionOutput 在 kernel/geir 测试路径下的 golden 编写。

支持 canndev 原型声明的两种输入 dtype：float16 与 float32（10 个张量同 dtype，
box_out 跟随坐标输入 dtype；box_out_num 恒 int32）。

Kernel/GEIR 的 golden 收到 numpy.ndarray（x 为 10 张量列表），转 torch tensor 后
用 torch 小算子拼接完成解码 / 阈值 / 预 NMS 压缩 / 逐类贪心 NMS，结果转回 numpy；
third_party 的 torch vendor 收到 torch.Tensor（框架按 vendor 自动转换），直接复用同一套
torch 小算子拼接，无需 numpy 转换。

数值口径：两种输入均先转 torch.float32 参与运算，f32 逐算子舍入；fp16 输入的唯一窄化点
为最终 fp16 输出（torch.float16 赋值采用 round-half-even，与 np.float16 一致）；
float32（以及 cross_check 强制 Promote 后的 float64）输入输出 float32，避免比
声明输出更窄。NMS 的 IoU 在 f32 下计算，退化框 den==0 时得 NaN，
比较为假即保留。

无现成 torch/tf 接口，以 torch 小算子拼接实现 golden 与三方标杆（third_party）。
"""

__spec__ = {
    "yolo_v5_detection_output": "YoloV5DetectionOutputKernelSpec",
    "YoloV5DetectionOutput": "YoloV5DetectionOutputKernelSpec",
}

import numpy as np
import torch

# 与 REG_OP(YoloV5DetectionOutput) 原型 .ATTR 默认值一致
DEFAULT_ATTRS = {
    "boxes": 3,
    "coords": 4,
    "classes": 80,
    "relative": True,
    "obj_threshold": 0.5,
    "post_nms_topn": 512,
    "score_threshold": 0.5,
    "iou_threshold": 0.45,
    "pre_nms_topn": 512,
    "n": 10,
    "resize_origin_img_to_net": False,
    "out_box_dim": 3,
    "alpha": 2.0,
}

PRE_NMS_TOPN_CAP = 1024


def _resolve_attrs(attrs):
    """合并默认属性，并兼容用 N 覆盖 n 的调用形态。"""
    a = dict(DEFAULT_ATTRS)
    a.update(attrs)
    if "N" in attrs and "n" not in attrs:
        a["n"] = attrs["N"]
    return a


def _yolo_v5_torch_compute(
    coord_data, obj_prob, classes_prob, img_info, bias_t, attrs, out_dtype
):
    """torch 参考实现主体（入参均为 torch.Tensor，bias_t 为 float32 张量）。

    参数：
        coord_data: K 个 (batch, boxes*4, h_i*w_i) fp16 张量的列表（已 Sigmoid）
        obj_prob:   K 个 (batch, boxes, h_i, w_i) fp16 张量的列表（已 Sigmoid）
        classes_prob: K 个 (batch, classes, h_i, w_i) fp16 张量的列表（已 Sigmoid）
        img_info: (batch, 4) fp16，每行 [net_h, net_w, img_h, img_w]
        bias_t: 锚框先验 (w,h) 对，float32 张量，长度 2*boxes*K
        attrs: 已合并默认值的属性字典（key 同 DEFAULT_ATTRS）
        out_dtype: box_out 输出 dtype（float16 / float32）

    返回：
        (box_out, box_out_num) torch.Tensor，
        box_out (batch, 6, post_nms_topn) out_dtype（平面 x1p,y1p,x2p,y2p,score,label），
        out_box_dim==2 时平铺为 (batch, 6*post_nms_topn)；
        box_out_num (batch, 8) int32（仅 [b,0] 有效）。
    """
    n = int(attrs["n"])
    k_scale = (n - 1) // 3
    classes = int(attrs["classes"])
    post_cap = int(attrs["post_nms_topn"])
    pre_cap = min(int(attrs["pre_nms_topn"]), PRE_NMS_TOPN_CAP)
    obj_threshold = float(attrs["obj_threshold"])
    score_threshold = float(attrs["score_threshold"])
    iou_threshold = float(attrs["iou_threshold"])
    alpha = float(attrs["alpha"])
    resize_origin_img_to_net = bool(attrs["resize_origin_img_to_net"])
    relative = bool(attrs["relative"])
    out_box_dim = int(attrs["out_box_dim"])

    img = img_info.to(torch.float32)
    device = img.device
    batch = int(img.shape[0])

    # ---- 尺寸缩放参数（letterbox 反映射 / resize_origin_img_to_net 直接缩放）----
    net_h, net_w = img[:, 0], img[:, 1]
    img_h, img_w = img[:, 2], img[:, 3]
    if resize_origin_img_to_net:
        new_w, new_h = net_w, net_h
    else:
        w_limit = net_w / img_w < net_h / img_h
        new_w = torch.where(w_limit, net_w, net_h * img_w / img_h)
        new_h = torch.where(w_limit, net_w * img_h / img_w, net_h)
    s_x = net_w / new_w
    b_x = (1.0 - s_x) / 2.0
    s_y = net_h / new_h
    b_y = (1.0 - s_y) / 2.0

    # ---- 逐尺度：解码 → 得分 → 候选压缩（尺度→锚框→单元序；上限 1024）----
    cand_box = [[] for _ in range(batch)]
    cand_score = [[] for _ in range(batch)]
    for i in range(k_scale):
        cdt = coord_data[i].to(torch.float32)
        obj = obj_prob[i].to(torch.float32)
        cls = classes_prob[i].to(torch.float32)

        h_i = int(obj.shape[2])
        w_i = int(obj.shape[3])
        boxes_i = int(cdt.shape[1] // 4)

        coord = cdt.reshape(batch, boxes_i, 4, h_i * w_i)
        sig_tx, sig_ty, sig_th, sig_tw = (coord[:, :, c] for c in range(4))

        # 网格索引内部生成：行主序展平
        win = (
            torch.arange(w_i, dtype=torch.float32, device=device)
            .reshape(1, w_i)
            .repeat(h_i, 1)
            .reshape(1, 1, h_i * w_i)
        )
        hin = (
            torch.arange(h_i, dtype=torch.float32, device=device)
            .reshape(h_i, 1)
            .repeat(1, w_i)
            .reshape(1, 1, h_i * w_i)
        )

        xc = ((2.0 * sig_tx - 0.5) + win) / w_i * s_x.reshape(
            batch, 1, 1
        ) + b_x.reshape(batch, 1, 1)
        yc = ((2.0 * sig_ty - 0.5) + hin) / h_i * s_y.reshape(
            batch, 1, 1
        ) + b_y.reshape(batch, 1, 1)

        base = 2 * boxes_i * i
        bw = bias_t[base : base + 2 * boxes_i : 2].reshape(1, boxes_i, 1)
        bh = bias_t[base + 1 : base + 2 * boxes_i : 2].reshape(1, boxes_i, 1)
        wbox = (
            torch.exp(alpha * torch.log(2.0 * sig_tw))
            * bw
            / net_w.reshape(batch, 1, 1)
            * s_x.reshape(batch, 1, 1)
        )
        hbox = (
            torch.exp(alpha * torch.log(2.0 * sig_th))
            * bh
            / net_h.reshape(batch, 1, 1)
            * s_y.reshape(batch, 1, 1)
        )

        if not relative:
            xc = xc * img_w.reshape(batch, 1, 1)
            yc = yc * img_h.reshape(batch, 1, 1)
            wbox = wbox * img_w.reshape(batch, 1, 1)
            hbox = hbox * img_h.reshape(batch, 1, 1)

        keep = obj > obj_threshold  # (b, boxes, h, w)
        score = torch.where(
            keep.reshape(batch, boxes_i, 1, h_i * w_i),
            obj.reshape(batch, boxes_i, 1, h_i * w_i)
            * cls.reshape(batch, 1, classes, h_i * w_i),
            torch.zeros((), dtype=torch.float32, device=device),
        )  # (b, boxes, classes, hw)

        x1 = xc - wbox / 2.0 + 1.0
        y1 = yc - hbox / 2.0 + 1.0
        x2 = xc + wbox / 2.0
        y2 = yc + hbox / 2.0

        for b in range(batch):
            sel = torch.nonzero(keep[b].reshape(-1), as_tuple=False).flatten()
            if sel.numel() == 0:
                continue
            f_x1 = x1[b].reshape(-1)[sel]
            f_y1 = y1[b].reshape(-1)[sel]
            f_x2 = x2[b].reshape(-1)[sel]
            f_y2 = y2[b].reshape(-1)[sel]
            px1 = torch.clamp((f_x1 - 1.0) * img_w[b], min=0.0)
            py1 = torch.clamp((f_y1 - 1.0) * img_h[b], min=0.0)
            px2 = torch.clamp(f_x2 * img_w[b], max=img_w[b] - 1.0)
            py2 = torch.clamp(f_y2 * img_h[b], max=img_h[b] - 1.0)
            cand_box[b].append(torch.stack([px1, py1, px2, py2], dim=1))
            sc = score[b].permute(0, 2, 1).reshape(-1, classes)[sel]
            cand_score[b].append(sc)

    for b in range(batch):
        if cand_box[b]:
            cand_box[b] = torch.cat(cand_box[b], dim=0)[:PRE_NMS_TOPN_CAP]
            cand_score[b] = torch.cat(cand_score[b], dim=0)[:PRE_NMS_TOPN_CAP]
        else:
            cand_box[b] = torch.zeros((0, 4), dtype=torch.float32, device=device)
            cand_score[b] = torch.zeros(
                (0, classes), dtype=torch.float32, device=device
            )

    # ---- 逐类贪心 NMS + 输出组装 ----
    box_out = torch.zeros((batch, 6, post_cap), dtype=out_dtype, device=device)
    box_out_num = torch.zeros((batch, 8), dtype=torch.int32, device=device)
    for b in range(batch):
        raw = cand_box[b]
        # 前置坐标交换: 候选进入 IoU 前取 (min,max)
        boxes_b = torch.stack(
            [
                torch.minimum(raw[:, 0], raw[:, 2]),
                torch.minimum(raw[:, 1], raw[:, 3]),
                torch.maximum(raw[:, 0], raw[:, 2]),
                torch.maximum(raw[:, 1], raw[:, 3]),
            ],
            dim=1,
        )
        scores_b = cand_score[b]
        total = 0
        for j in range(classes):
            if total >= post_cap:
                break
            sj = scores_b[:, j]
            if sj.numel() == 0 or sj.max().item() < 0.01:
                continue
            idxs = torch.nonzero(sj > score_threshold, as_tuple=False).flatten()
            if idxs.numel() == 0:
                continue
            order = torch.argsort(sj[idxs], descending=True, stable=True)
            idxs = idxs[order][:pre_cap]
            kept = []
            for t in idxs.tolist():
                if kept:
                    kb = boxes_b[torch.tensor(kept, dtype=torch.long, device=device)]
                    bt = boxes_b[t]
                    ix1 = torch.maximum(bt[0].expand_as(kb[:, 0]), kb[:, 0])
                    iy1 = torch.maximum(bt[1].expand_as(kb[:, 1]), kb[:, 1])
                    ix2 = torch.minimum(bt[2].expand_as(kb[:, 2]), kb[:, 2])
                    iy2 = torch.minimum(bt[3].expand_as(kb[:, 3]), kb[:, 3])
                    inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(
                        iy2 - iy1, min=0.0
                    )
                    at = (bt[2] - bt[0]) * (bt[3] - bt[1])
                    aq = (kb[:, 2] - kb[:, 0]) * (kb[:, 3] - kb[:, 1])
                    iou = inter / (at + aq - inter)
                    if bool((iou > iou_threshold).any()):
                        continue
                kept.append(t)
                box_out[b, 0, total] = boxes_b[t, 0]
                box_out[b, 1, total] = boxes_b[t, 1]
                box_out[b, 2, total] = boxes_b[t, 2]
                box_out[b, 3, total] = boxes_b[t, 3]
                box_out[b, 4, total] = sj[t]
                box_out[b, 5, total] = float(j)
                total += 1
                if total >= post_cap:
                    break
        box_out_num[b, 0] = total

    if out_box_dim == 2:
        box_out = box_out.reshape(batch, 6 * post_cap)
    return box_out, box_out_num


def _valid_region_counts(box_out_num):
    """取每 batch 的有效框计数 box_out_num[:, 0]（兼容 (batch,8) 与展平形态）。"""
    arr = np.asarray(box_out_num)
    if arr.ndim == 1 and arr.size % 8 == 0:
        arr = arr.reshape(-1, 8)
    if arr.ndim < 2 or arr.shape[1] < 1:
        return None
    return arr[:, 0].astype(np.int64)


def _mask_box_out_tail(box_out, counts):
    """把每 batch 计数之后的框置 0（按 (batch, 6, post) 视图处理）。

    兼容 out_box_dim=3 的 (batch, 6, post) 与 out_box_dim=2 的 (batch, 6*post)：
    两种形态物理布局相同，均摊平后按 6 个平面还原。
    """
    arr = np.array(box_out, copy=True)
    if counts is None or arr.size == 0:
        return arr
    batch = int(counts.shape[0])
    if batch <= 0 or arr.size % batch != 0:
        return arr
    per_batch = arr.size // batch
    if per_batch % 6 != 0:
        return arr
    view = arr.reshape(batch, 6, per_batch // 6)
    width = view.shape[2]
    for b, count in enumerate(counts):
        n = int(count)
        n = 0 if n < 0 else width if n > width else n
        view[b, :, n:] = 0
    return view.reshape(arr.shape)


def _mask_box_out_num_reserved(box_out_num):
    """只保留 [b, 0] 计数槽，对齐保留区 [b, 1..7] 清零。"""
    arr = np.array(box_out_num, copy=True)
    if arr.size == 0 or arr.size % 8 != 0:
        return arr
    view = arr.reshape(-1, 8)
    view[:, 1:] = 0
    return view.reshape(arr.shape)


class YoloV5DetectionOutputKernelSpec:
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray（x 为 10 张量列表），
    third_party 收到 torch.Tensor（框架按 vendor 自动转换）。"""

    def golden(
        x,
        *,
        biases=None,
        boxes=3,
        coords=4,
        classes=80,
        relative=True,
        obj_threshold=0.5,
        post_nms_topn=512,
        score_threshold=0.5,
        iou_threshold=0.45,
        pre_nms_topn=512,
        N=10,
        resize_origin_img_to_net=False,
        out_box_dim=3,
        alpha=2.0,
        **kwargs,
    ):
        """张量列表形态：x = coord_data×K → obj_prob×K → classes_prob×K → img_info。

        参数名与顺序对齐 YoloV5DetectionOutput def.cpp（单一 DYNAMIC_INPUT(x) + 14 属性）；
        返回 [box_out, box_out_num] numpy 数组。
        """
        if biases is None:
            raise ValueError("biases 为必选属性（原型无默认值），请显式传入")

        n = int(N)
        k_scale = (n - 1) // 3
        attrs = _resolve_attrs(
            {
                "boxes": boxes,
                "coords": coords,
                "classes": classes,
                "relative": relative,
                "obj_threshold": obj_threshold,
                "post_nms_topn": post_nms_topn,
                "score_threshold": score_threshold,
                "iou_threshold": iou_threshold,
                "pre_nms_topn": pre_nms_topn,
                "n": n,
                "resize_origin_img_to_net": resize_origin_img_to_net,
                "out_box_dim": out_box_dim,
                "alpha": alpha,
            }
        )

        xs = list(x)
        coord_np = [np.asarray(t) for t in xs[:k_scale]]
        obj_np = [np.asarray(t) for t in xs[k_scale : 2 * k_scale]]
        cls_np = [np.asarray(t) for t in xs[2 * k_scale : 3 * k_scale]]
        img_np = np.asarray(xs[3 * k_scale])

        # 输出 dtype 跟随坐标输入（proto 声明域 float16/float32）；fp16 路径与旧实现一致。
        out_dtype = torch.float16 if coord_np[0].dtype == np.float16 else torch.float32

        coord_t = [torch.as_tensor(t).to(torch.float32) for t in coord_np]
        obj_t = [torch.as_tensor(t).to(torch.float32) for t in obj_np]
        cls_t = [torch.as_tensor(t).to(torch.float32) for t in cls_np]
        img_t = torch.as_tensor(img_np).to(torch.float32)
        bias_t = torch.as_tensor(np.asarray(biases, dtype=np.float32))

        box_out, box_out_num = _yolo_v5_torch_compute(
            coord_t, obj_t, cls_t, img_t, bias_t, attrs, out_dtype
        )
        return [box_out.numpy(), box_out_num.numpy()]

    class ThirdPartyImpl:
        """torch vendor 三方标杆：入参已是 torch.Tensor，直接复用同一套小算子拼接。

        __init__ 只做属性合并 / 标量与 dtype 预处理 / 输入 float32 提升（不计入性能时间）；
        __call__ 只保留最终计算。
        """

        def __init__(
            self,
            x,
            *,
            biases=None,
            boxes=3,
            coords=4,
            classes=80,
            relative=True,
            obj_threshold=0.5,
            post_nms_topn=512,
            score_threshold=0.5,
            iou_threshold=0.45,
            pre_nms_topn=512,
            N=10,
            resize_origin_img_to_net=False,
            out_box_dim=3,
            alpha=2.0,
            **kwargs,
        ):
            if biases is None:
                raise ValueError("biases 为必选属性（原型无默认值），请显式传入")

            n = int(N)
            self.k_scale = (n - 1) // 3
            self.attrs = _resolve_attrs(
                {
                    "boxes": boxes,
                    "coords": coords,
                    "classes": classes,
                    "relative": relative,
                    "obj_threshold": obj_threshold,
                    "post_nms_topn": post_nms_topn,
                    "score_threshold": score_threshold,
                    "iou_threshold": iou_threshold,
                    "pre_nms_topn": pre_nms_topn,
                    "n": n,
                    "resize_origin_img_to_net": resize_origin_img_to_net,
                    "out_box_dim": out_box_dim,
                    "alpha": alpha,
                }
            )

            xs = list(x)
            self.coord = [t.to(torch.float32) for t in xs[: self.k_scale]]
            self.obj = [
                t.to(torch.float32) for t in xs[self.k_scale : 2 * self.k_scale]
            ]
            self.cls = [
                t.to(torch.float32) for t in xs[2 * self.k_scale : 3 * self.k_scale]
            ]
            self.img = xs[3 * self.k_scale].to(torch.float32)
            # 与 golden 同口径：仅 float16 输入输出 float16，其余（fp32/被 Promote 的宽度）输出 float32
            self.out_dtype = (
                torch.float16 if xs[0].dtype == torch.float16 else torch.float32
            )
            self.bias_t = torch.as_tensor(
                biases, dtype=torch.float32, device=xs[0].device
            )

        def __call__(self, **kwargs):
            box_out, box_out_num = _yolo_v5_torch_compute(
                self.coord,
                self.obj,
                self.cls,
                self.img,
                self.bias_t,
                self.attrs,
                self.out_dtype,
            )
            return [box_out, box_out_num]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "int32": {"standard": "binary_equal"},
    }

    @staticmethod
    def pre_compare(box_out, box_out_num, box_out_golden, box_out_num_golden):
        """
        有效区裁剪后比对（spec.yaml outputs / TEST.md §4.1 强约束）。
        """
        counts = _valid_region_counts(box_out_num_golden)
        return [
            _mask_box_out_tail(box_out, counts),
            _mask_box_out_num_reserved(box_out_num),
            _mask_box_out_tail(box_out_golden, counts),
            _mask_box_out_num_reserved(box_out_num_golden),
        ]

    @staticmethod
    def customize_inputs(x, **kwargs):
        """输入数据域清洗：概率量压到 [0,1]，img_info 取正整数像素尺寸。"""
        out = []
        for idx, arr in enumerate(x):
            a = np.array(arr, copy=True)
            if idx < len(x) - 1:
                a = np.clip(np.abs(a.astype(np.float32)), 0.0, 1.0).astype(a.dtype)
            else:
                # img_info = [net_h, net_w, img_h, img_w]，需为正的像素尺寸；
                # 输入数据域为 [0,1] 时线性映射到 [1,1024] 并取整
                # （fp16 对 <=2048 的整数精确表示）。
                pos = np.abs(a.astype(np.float32))
                pos = np.where(pos >= 1.0, pos, 1.0 + pos * 1023.0)
                a = np.rint(np.clip(pos, 1.0, 1024.0)).astype(a.dtype)
            out.append(a)
        return out
