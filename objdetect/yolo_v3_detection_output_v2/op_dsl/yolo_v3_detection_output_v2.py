# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""YoloV3DetectionOutputV2 — YOLO V3 检测后处理（对外输入仅 x）。

单物理 kernel（单次 batch-major block 启动）在 SIMT 区域内顺序完成：
坐标解码（含 letterbox/direct 两分支）、obj/score 过滤、逐类别稳定 TopK + 贪心 NMS、
以及按属性分平面紧密输出。网格索引 `c = p % W_i`、`r = p // W_i` 在算子内部
由特征图尺寸生成，对应用户接口不暴露 windex/hindex。全程以输入 dtype 计算。

公开入口为 `yolo_v3_detection_output_v2`（`run`/`operator` 为同义入口），
编译入口为 `build_program`；`@export("yolo_v3_detection_output_v2")` 枚举
AOT Native 发布配置，便于随 ops-cv 包发布 Host 归档与设备 kernel。
"""

import hashlib
import math
from functools import lru_cache

import torch
import cannbotdsl as cbd
from cannbotdsl import Constexpr
from cannbotdsl.aot import Dim, export
from cannbotdsl.ops.arch import get_block_idx

__all__ = ["yolo_v3_detection_output_v2", "run", "operator", "build_program"]

_TORCH_TO_DSL = {
    torch.float16: cbd.dtypes.float16,
    torch.float32: cbd.dtypes.float32,
}


def _make_specs(dt):
    """运行期与 AOT 发布共用的扁平张量规格；长度维度用动态 Dim 覆盖所有 shape。"""
    return (
        cbd.TensorSpec((Dim("data_len", min=1),), dt),
        cbd.TensorSpec((Dim("meta_len", min=1),), cbd.dtypes.int64),
        cbd.TensorSpec((Dim("biases_len", min=1),), dt),
        cbd.TensorSpec((Dim("decoded_len", min=1),), dt),
        cbd.TensorSpec((Dim("topk_len", min=1),), dt),
        cbd.TensorSpec((Dim("topk_box_len", min=1),), dt),
        cbd.TensorSpec((Dim("scale_len", min=1),), cbd.dtypes.int64),
        cbd.TensorSpec((Dim("kept_len", min=1),), dt),
        cbd.TensorSpec((Dim("box_out_len", min=1),), dt),
        cbd.TensorSpec((Dim("box_out_num_len", min=1),), cbd.dtypes.int32),
    )


@cbd.kernel
class _YoloKernel:
    def __init__(
        self,
        s,
        boxes,
        classes,
        pre_nms_topn,
        post_nms_topn,
        out_box_dim,
        resize_origin_img_to_net,
        dt,
        obj_threshold,
        score_threshold,
        iou_threshold,
    ):
        self.s = s
        self.boxes = boxes
        self.classes = classes
        self.pre_nms_topn = pre_nms_topn
        self.post_nms_topn = post_nms_topn
        self.out_box_dim = out_box_dim
        self.resize_origin_img_to_net = resize_origin_img_to_net
        self.dt = dt
        self.obj_threshold = obj_threshold
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold

    def __call__(
        self,
        data: cbd.Tensor,
        meta: cbd.Tensor,
        biases: cbd.Tensor,
        decoded: cbd.Tensor,
        topk_score: cbd.Tensor,
        topk_box: cbd.Tensor,
        scale_info: cbd.Tensor,
        kept: cbd.Tensor,
        box_out: cbd.Tensor,
        box_out_num: cbd.Tensor,
    ):
        s = self.s
        boxes = self.boxes
        classes = self.classes
        k_top = self.pre_nms_topn
        p_top = self.post_nms_topn
        dt = self.dt

        block = get_block_idx()
        with cbd.vf(mode="simt", thread=1):
            b = cbd.dtypes.int64(block)
            img_base = meta[1]

            zero = dt(0.0)
            one = dt(1.0)
            two = dt(2.0)
            obj_thr = dt(self.obj_threshold)
            score_thr = dt(self.score_threshold)
            iou_thr = dt(self.iou_threshold)
            iou_denom = dt(1.0 + self.iou_threshold)

            # ---- 预扫描：读取每尺度 H_i/W_i 与规范序起始 scale_start（R4） ----
            run_offset = cbd.dtypes.int64(0)
            for i in range(s):
                wi = meta[2 + 7 * i + 5]
                hi = meta[2 + 7 * i + 6]
                hw = wi * hi
                scale_info[4 * i + 0] = wi
                scale_info[4 * i + 1] = hi
                scale_info[4 * i + 2] = hw
                scale_info[4 * i + 3] = run_offset
                run_offset = run_offset + boxes * hw
            m_total = run_offset
            dec_base = b * m_total * 5

            # ---- 阶段 A：解码并落盘候选（R5/R6） ----
            net_h = data[img_base + b * 4 + 0]
            net_w = data[img_base + b * 4 + 1]
            img_h = data[img_base + b * 4 + 2]
            img_w = data[img_base + b * 4 + 3]

            if cbd.const_expr(self.resize_origin_img_to_net):
                new_w = net_w
                new_h = net_h
                pad_x = zero
                pad_y = zero
            else:
                scale = net_w / img_w
                scale2 = net_h / img_h
                if scale > scale2:
                    scale = scale2
                new_w = img_w * scale
                new_h = img_h * scale
                pad_x = (net_w - new_w) / two
                pad_y = (net_h - new_h) / two

            for i in range(s):
                coord_base = meta[2 + 7 * i + 0]
                obj_base = meta[2 + 7 * i + 1]
                l_i = meta[2 + 7 * i + 3]
                lprime_i = meta[2 + 7 * i + 4]
                wi = scale_info[4 * i + 0]
                hi = scale_info[4 * i + 1]
                hw = scale_info[4 * i + 2]
                start = scale_info[4 * i + 3]
                fwi = cbd.simt.cast(wi, dtype=dt)
                fhi = cbd.simt.cast(hi, dtype=dt)
                coord_batch_stride = b * (4 * boxes) * l_i
                obj_batch_base = obj_base + b * lprime_i
                for a in range(boxes):
                    a_w = biases[i * 2 * boxes + 2 * a]
                    a_h = biases[i * 2 * boxes + 2 * a + 1]
                    # 四个坐标平面的 batch 内基址（coord_id*boxes+a）
                    c0 = coord_base + coord_batch_stride + (0 * boxes + a) * l_i
                    c1 = coord_base + coord_batch_stride + (1 * boxes + a) * l_i
                    c2 = coord_base + coord_batch_stride + (2 * boxes + a) * l_i
                    c3 = coord_base + coord_batch_stride + (3 * boxes + a) * l_i
                    for p in range(hw):
                        c = cbd.simt.cast(p % wi, dtype=dt)
                        r = cbd.simt.cast(p // wi, dtype=dt)
                        p_x = data[c0 + p]
                        p_y = data[c1 + p]
                        t_h = data[c2 + p]
                        t_w = data[c3 + p]
                        c_x = ((p_x + c) / fwi * net_w - pad_x) / new_w
                        c_y = ((p_y + r) / fhi * net_h - pad_y) / new_h
                        b_w = cbd.simt.exp(t_w) * a_w / new_w
                        b_h = cbd.simt.exp(t_h) * a_h / new_h
                        x1 = (c_x - b_w / two) * img_w
                        if x1 < zero:
                            x1 = zero
                        y1 = (c_y - b_h / two) * img_h
                        if y1 < zero:
                            y1 = zero
                        x2 = (c_x + b_w / two) * img_w
                        x2_lim = img_w - one
                        if x2 > x2_lim:
                            x2 = x2_lim
                        y2 = (c_y + b_h / two) * img_h
                        y2_lim = img_h - one
                        if y2 > y2_lim:
                            y2 = y2_lim
                        obj = data[obj_batch_base + a * hw + p]
                        if obj <= obj_thr:
                            obj = zero
                        m = start + a * hw + p
                        decoded[dec_base + m * 5 + 0] = x1
                        decoded[dec_base + m * 5 + 1] = y1
                        decoded[dec_base + m * 5 + 2] = x2
                        decoded[dec_base + m * 5 + 3] = y2
                        decoded[dec_base + m * 5 + 4] = obj

            # ---- 阶段 B：逐类别 TopK + NMS + 输出（R7/R8/R9） ----
            count = cbd.dtypes.int64(0)
            for k in cbd.range(classes, unroll=4):
                if count < p_top:
                    class_start = count
                    tk_count = cbd.dtypes.int64(0)
                    tk_base = b * k_top
                    tkb_base = b * k_top * 4
                    for i in range(s):
                        cls_base = meta[2 + 7 * i + 2]
                        hw = scale_info[4 * i + 2]
                        start = scale_info[4 * i + 3]
                        lprime_i = meta[2 + 7 * i + 4]
                        cls_batch_base = cls_base + (b * classes + k) * lprime_i
                        for a in range(boxes):
                            for p in range(hw):
                                m = start + a * hw + p
                                obj = decoded[dec_base + m * 5 + 4]
                                cval = data[cls_batch_base + a * hw + p]
                                score = obj * cval
                                if score > score_thr:
                                    bx1 = decoded[dec_base + m * 5 + 0]
                                    by1 = decoded[dec_base + m * 5 + 1]
                                    bx2 = decoded[dec_base + m * 5 + 2]
                                    by2 = decoded[dec_base + m * 5 + 3]
                                    if tk_count < k_top:
                                        pos = cbd.dtypes.int64(0)
                                        while (
                                            pos < tk_count
                                            and topk_score[tk_base + pos] >= score
                                        ):
                                            pos = pos + 1
                                        j = tk_count
                                        while j > pos:
                                            topk_score[tk_base + j] = topk_score[
                                                tk_base + j - 1
                                            ]
                                            topk_box[tkb_base + j * 4 + 0] = topk_box[
                                                tkb_base + (j - 1) * 4 + 0
                                            ]
                                            topk_box[tkb_base + j * 4 + 1] = topk_box[
                                                tkb_base + (j - 1) * 4 + 1
                                            ]
                                            topk_box[tkb_base + j * 4 + 2] = topk_box[
                                                tkb_base + (j - 1) * 4 + 2
                                            ]
                                            topk_box[tkb_base + j * 4 + 3] = topk_box[
                                                tkb_base + (j - 1) * 4 + 3
                                            ]
                                            j = j - 1
                                        topk_score[tk_base + pos] = score
                                        topk_box[tkb_base + pos * 4 + 0] = bx1
                                        topk_box[tkb_base + pos * 4 + 1] = by1
                                        topk_box[tkb_base + pos * 4 + 2] = bx2
                                        topk_box[tkb_base + pos * 4 + 3] = by2
                                        tk_count = tk_count + 1
                                    else:
                                        if score > topk_score[tk_base + k_top - 1]:
                                            pos = cbd.dtypes.int64(0)
                                            while (
                                                pos < k_top
                                                and topk_score[tk_base + pos] >= score
                                            ):
                                                pos = pos + 1
                                            j = k_top - 1
                                            while j > pos:
                                                topk_score[tk_base + j] = topk_score[
                                                    tk_base + j - 1
                                                ]
                                                topk_box[tkb_base + j * 4 + 0] = (
                                                    topk_box[tkb_base + (j - 1) * 4 + 0]
                                                )
                                                topk_box[tkb_base + j * 4 + 1] = (
                                                    topk_box[tkb_base + (j - 1) * 4 + 1]
                                                )
                                                topk_box[tkb_base + j * 4 + 2] = (
                                                    topk_box[tkb_base + (j - 1) * 4 + 2]
                                                )
                                                topk_box[tkb_base + j * 4 + 3] = (
                                                    topk_box[tkb_base + (j - 1) * 4 + 3]
                                                )
                                                j = j - 1
                                            topk_score[tk_base + pos] = score
                                            topk_box[tkb_base + pos * 4 + 0] = bx1
                                            topk_box[tkb_base + pos * 4 + 1] = by1
                                            topk_box[tkb_base + pos * 4 + 2] = bx2
                                            topk_box[tkb_base + pos * 4 + 3] = by2

                    # 贪心 NMS（同类抑制，R8）
                    sel_count = cbd.dtypes.int64(0)
                    kb_base = b * 6 * p_top
                    for t in range(tk_count):
                        if count < p_top:
                            tx1 = topk_box[tkb_base + t * 4 + 0]
                            ty1 = topk_box[tkb_base + t * 4 + 1]
                            tx2 = topk_box[tkb_base + t * 4 + 2]
                            ty2 = topk_box[tkb_base + t * 4 + 3]
                            tscore = topk_score[tk_base + t]
                            suppressed = False
                            for j in range(sel_count):
                                kx1 = kept[kb_base + 0 * p_top + (class_start + j)]
                                ky1 = kept[kb_base + 1 * p_top + (class_start + j)]
                                kx2 = kept[kb_base + 2 * p_top + (class_start + j)]
                                ky2 = kept[kb_base + 3 * p_top + (class_start + j)]
                                area_a = (tx2 - tx1) * (ty2 - ty1)
                                area_b = (kx2 - kx1) * (ky2 - ky1)
                                if area_a > zero and area_b > zero:
                                    ix1 = tx2
                                    if ix1 > kx2:
                                        ix1 = kx2
                                    ix2 = tx1
                                    if ix2 < kx1:
                                        ix2 = kx1
                                    ix = ix1 - ix2
                                    if ix < zero:
                                        ix = zero
                                    iy1 = ty2
                                    if iy1 > ky2:
                                        iy1 = ky2
                                    iy2 = ty1
                                    if iy2 < ky1:
                                        iy2 = ky1
                                    iy = iy1 - iy2
                                    if iy < zero:
                                        iy = zero
                                    inter = ix * iy
                                    if inter > (area_a + area_b) * iou_thr / iou_denom:
                                        suppressed = True
                            if not suppressed:
                                kept[kb_base + 0 * p_top + count] = tx1
                                kept[kb_base + 1 * p_top + count] = ty1
                                kept[kb_base + 2 * p_top + count] = tx2
                                kept[kb_base + 3 * p_top + count] = ty2
                                kept[kb_base + 4 * p_top + count] = tscore
                                kept[kb_base + 5 * p_top + count] = cbd.simt.cast(
                                    k, dtype=dt
                                )
                                sel_count = sel_count + 1
                                count = count + 1

            # ---- 按有效框数 n 将六个属性平面紧密写出（R9） ----
            n_out = count
            bo_base = b * 6 * p_top
            kb_base = b * 6 * p_top
            for j in range(n_out):
                box_out[bo_base + 0 * n_out + j] = kept[kb_base + 0 * p_top + j]
                box_out[bo_base + 1 * n_out + j] = kept[kb_base + 1 * p_top + j]
                box_out[bo_base + 2 * n_out + j] = kept[kb_base + 2 * p_top + j]
                box_out[bo_base + 3 * n_out + j] = kept[kb_base + 3 * p_top + j]
                box_out[bo_base + 4 * n_out + j] = kept[kb_base + 4 * p_top + j]
                box_out[bo_base + 5 * n_out + j] = kept[kb_base + 5 * p_top + j]
            box_out_num[b * 8 + 0] = cbd.simt.cast(count, dtype=cbd.dtypes.int32)


class _Launcher:
    def __init__(
        self,
        s,
        boxes,
        classes,
        pre_nms_topn,
        post_nms_topn,
        out_box_dim,
        resize_origin_img_to_net,
        dt,
        obj_threshold,
        score_threshold,
        iou_threshold,
        batch,
    ):
        self.kernel = _YoloKernel(
            s,
            boxes,
            classes,
            pre_nms_topn,
            post_nms_topn,
            out_box_dim,
            resize_origin_img_to_net,
            dt,
            obj_threshold,
            score_threshold,
            iou_threshold,
        )
        self.batch = batch

    @cbd.host
    def run(
        self,
        data: cbd.Tensor,
        meta: cbd.Tensor,
        biases: cbd.Tensor,
        decoded: cbd.Tensor,
        topk_score: cbd.Tensor,
        topk_box: cbd.Tensor,
        scale_info: cbd.Tensor,
        kept: cbd.Tensor,
        box_out: cbd.Tensor,
        box_out_num: cbd.Tensor,
        variant_key: Constexpr[int],
    ):
        self.kernel[self.batch](
            data,
            meta,
            biases,
            decoded,
            topk_score,
            topk_box,
            scale_info,
            kept,
            box_out,
            box_out_num,
        )


_DT_NAMES = {
    cbd.dtypes.float16: "f16",
    cbd.dtypes.float32: "f32",
}


def _variant_key(
    s,
    boxes,
    classes,
    pre_nms_topn,
    post_nms_topn,
    out_box_dim,
    resize_origin_img_to_net,
    dt,
    obj_threshold,
    score_threshold,
    iou_threshold,
    batch,
):
    raw = repr(
        (
            s,
            boxes,
            classes,
            pre_nms_topn,
            post_nms_topn,
            out_box_dim,
            bool(resize_origin_img_to_net),
            _DT_NAMES[dt],
            float(obj_threshold),
            float(score_threshold),
            float(iou_threshold),
            batch,
        )
    )
    return int.from_bytes(hashlib.sha256(raw.encode()).digest()[:8], "little") & (
        (1 << 62) - 1
    )


def _make_program(
    s,
    boxes,
    classes,
    pre_nms_topn,
    post_nms_topn,
    out_box_dim,
    resize_origin_img_to_net,
    dt,
    obj_threshold,
    score_threshold,
    iou_threshold,
    batch,
):
    launcher = _Launcher(
        s,
        boxes,
        classes,
        pre_nms_topn,
        post_nms_topn,
        out_box_dim,
        resize_origin_img_to_net,
        dt,
        obj_threshold,
        score_threshold,
        iou_threshold,
        batch,
    )
    key = _variant_key(
        s,
        boxes,
        classes,
        pre_nms_topn,
        post_nms_topn,
        out_box_dim,
        resize_origin_img_to_net,
        dt,
        obj_threshold,
        score_threshold,
        iou_threshold,
        batch,
    )
    return cbd.compile(launcher.run, *_make_specs(dt), key)


@lru_cache(maxsize=256)
def _compile(
    s,
    boxes,
    classes,
    pre_nms_topn,
    post_nms_topn,
    out_box_dim,
    resize_origin_img_to_net,
    dt,
    obj_threshold,
    score_threshold,
    iou_threshold,
    batch,
):
    return _make_program(
        s,
        boxes,
        classes,
        pre_nms_topn,
        post_nms_topn,
        out_box_dim,
        resize_origin_img_to_net,
        dt,
        obj_threshold,
        score_threshold,
        iou_threshold,
        batch,
    )


def _require_int(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be an integer") from None


def _validate_common(
    x,
    biases,
    boxes,
    coords,
    classes,
    relative,
    obj_threshold,
    score_threshold,
    iou_threshold,
    pre_nms_topn,
    post_nms_topn,
    N,
    resize_origin_img_to_net,
    out_box_dim,
):
    if not isinstance(x, (list, tuple)) or not x:
        raise TypeError("x must be a nonempty tensor list")
    N = _require_int(N, "N")
    if (N - 1) % 3 != 0 or N < 4:
        raise ValueError("N must equal 3*S+1")
    s = (N - 1) // 3
    if len(x) != N:
        raise ValueError(f"len(x)={len(x)} must equal N={N}")
    boxes = _require_int(boxes, "boxes")
    coords = _require_int(coords, "coords")
    classes = _require_int(classes, "classes")
    pre_nms_topn = _require_int(pre_nms_topn, "pre_nms_topn")
    post_nms_topn = _require_int(post_nms_topn, "post_nms_topn")
    out_box_dim = _require_int(out_box_dim, "out_box_dim")
    if boxes < 1:
        raise ValueError("boxes must be >= 1")
    if coords != 4:
        raise ValueError("coords must equal 4")
    if not 1 <= classes <= 80:
        raise ValueError("classes must be in [1, 80]")
    if relative is not True:
        raise ValueError("relative must be true")
    if pre_nms_topn < 1:
        raise ValueError("pre_nms_topn must be > 0")
    if not 1 <= post_nms_topn <= 1024:
        raise ValueError("post_nms_topn must be in [1, 1024]")
    if out_box_dim not in (2, 3):
        raise ValueError("out_box_dim must be 2 or 3")
    if len(biases) != s * 2 * boxes:
        raise ValueError(f"biases length must equal S*2*boxes={s * 2 * boxes}")
    dtype = x[0].dtype
    if dtype not in (torch.float16, torch.float32):
        raise TypeError(f"unsupported dtype {dtype}")
    for t in x:
        if not isinstance(t, torch.Tensor):
            raise TypeError("all list elements must be torch tensors")
        if t.dtype != dtype:
            raise TypeError("all inputs must share one dtype")
    if x[0].ndim < 3 or x[0].shape[1] != boxes * 4:
        raise ValueError(f"coord second dim must equal boxes*4={boxes * 4}")
    batch = int(x[0].shape[0])
    for i in range(s):
        if x[i].shape[0] != batch:
            raise ValueError("all scale tensors must share batch dim")
    return s, boxes, classes, pre_nms_topn, post_nms_topn, out_box_dim, dtype, batch


def _aligned_elems(count, elem_bytes, extra_bytes=0):
    align = 32 // elem_bytes
    total = count * elem_bytes + extra_bytes
    return ((total + 31) // 32) * align


def _recover_hw_product(coord_len, obj_len, cls_len, boxes, elem_bytes):
    candidates = []
    if obj_len % boxes == 0 and obj_len // boxes > 0:
        candidates.append(obj_len // boxes)
    for extra in (0, 32):
        for hw in range(max(1, coord_len - 32), coord_len + 1):
            if _aligned_elems(hw, elem_bytes, extra) == coord_len:
                candidates.append(hw)
    filtered = []
    for hw in dict.fromkeys(candidates):
        if hw <= 0 or obj_len < boxes * hw or cls_len < boxes * hw:
            continue
        if coord_len < hw:
            continue
        filtered.append(hw)
    if not filtered:
        return None
    exact = [hw for hw in filtered if obj_len == boxes * hw and coord_len == hw]
    if exact:
        filtered = exact
    squares = [hw for hw in filtered if math.isqrt(hw) ** 2 == hw]
    if squares:
        return max(squares)
    return filtered[0] if len(filtered) == 1 else None


def _prepare_scales(x, s, boxes, classes, batch, dtype, feat_hw):
    coord_in = list(x[0:s])
    obj_in = list(x[s : 2 * s])
    cls_in = list(x[2 * s : 3 * s])
    img = x[3 * s]
    elem_bytes = 2 if dtype == torch.float16 else 4
    if feat_hw is not None:
        feat_hw = list(feat_hw)
        if len(feat_hw) != s:
            raise ValueError(f"feat_hw length must equal S={s}")
        explicit = []
        for pair in feat_hw:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("feat_hw must contain (H, W) pairs")
            h_i, w_i = _require_int(pair[0], "H"), _require_int(pair[1], "W")
            if h_i < 1 or w_i < 1:
                raise ValueError("feat_hw entries must be positive")
            explicit.append((h_i, w_i))
    else:
        explicit = [None] * s

    coords, objs, clss, hws, hw_list = [], [], [], [], []
    for i in range(s):
        c, o, k = coord_in[i], obj_in[i], cls_in[i]
        if explicit[i] is not None:
            H, W = explicit[i]
        elif c.dim() == 4:
            H, W = int(c.shape[2]), int(c.shape[3])
        elif o.dim() == 4 and int(o.shape[1]) == boxes:
            H, W = int(o.shape[2]), int(o.shape[3])
        elif k.dim() >= 4 and int(k.shape[2]) == 1 and boxes == 1:
            H, W = int(k.shape[-2]), int(k.shape[-1])
        else:
            li = int(c.shape[-1]) if c.ndim >= 2 else 0
            lp = int(o.shape[-1]) if o.ndim >= 1 else 0
            lk = int(k.shape[-1]) if k.ndim >= 2 else 0
            hw = _recover_hw_product(li, lp, lk, boxes, elem_bytes)
            if hw is None:
                raise ValueError(
                    "cannot infer feature map H_i/W_i from flattened x shapes; "
                    "pass feat_hw=[(H_i, W_i), ...] or keep H/W dimensions in coord/obj"
                )
            root = math.isqrt(hw)
            if root * root != hw:
                raise ValueError(
                    "flattened x shapes only determine H_i*W_i; for non-square grids "
                    "pass feat_hw=[(H_i, W_i), ...] or keep H/W dimensions in coord/obj"
                )
            H = W = root
        if H < 1 or W < 1:
            raise ValueError("feature map H_i and W_i must be positive")
        hw = H * W
        if c.ndim == 4:
            if int(c.shape[1]) != boxes * 4:
                raise ValueError(f"coord second dim must equal boxes*4={boxes * 4}")
            c = c.reshape(batch, boxes * 4, hw)
        if o.ndim == 4:
            if int(o.shape[1]) != boxes:
                raise ValueError("obj second dim must equal boxes")
            o = o.reshape(batch, boxes * hw)
        if k.ndim == 5:
            if int(k.shape[2]) != boxes:
                raise ValueError("class third dim must equal boxes")
            k = k.reshape(batch, classes, boxes * hw)
        elif k.ndim == 4 and k.shape[-2] == H and k.shape[-1] == W:
            k = k.reshape(batch, classes, hw)
        if c.ndim != 3 or int(c.shape[1]) != boxes * 4:
            raise ValueError(
                f"coord shape must be [batch, boxes*4, L_i], got {tuple(c.shape)}"
            )
        if o.ndim != 2:
            raise ValueError(f"obj shape must be [batch, L'_i], got {tuple(o.shape)}")
        if k.ndim != 3 or int(k.shape[1]) != classes:
            raise ValueError(
                f"class shape must be [batch, classes, L'_i], got {tuple(k.shape)}"
            )
        if int(c.shape[2]) < hw:
            raise ValueError("coord last dim is smaller than H_i*W_i")
        if int(o.shape[1]) < boxes * hw or int(k.shape[2]) < boxes * hw:
            raise ValueError("obj/class last dim is smaller than boxes*H_i*W_i")
        if int(o.shape[1]) != int(k.shape[2]):
            raise ValueError("obj/class last dim must match")
        if (
            int(c.shape[0]) != batch
            or int(o.shape[0]) != batch
            or int(k.shape[0]) != batch
        ):
            raise ValueError("all scale tensors must share batch dim")
        coords.append(c)
        objs.append(o)
        clss.append(k)
        hws.append(hw)
        hw_list.append((H, W))
    return coords, objs, clss, img, hws, hw_list


def _build_meta_and_data(x, coords, objs, clss, img, s, batch, l_i, lprime_i, hw_list):
    device = x[0].device
    if img.dim() == 1:
        img = img.reshape(-1, 4)
    img_flat = img.reshape(-1)
    coord_flat = [t.reshape(-1) for t in coords]
    obj_flat = [t.reshape(-1) for t in objs]
    cls_flat = [t.reshape(-1) for t in clss]
    offset = 0
    coord_base, obj_base, cls_base = [], [], []
    for t in coord_flat:
        coord_base.append(offset)
        offset += int(t.numel())
    for t in obj_flat:
        obj_base.append(offset)
        offset += int(t.numel())
    for t in cls_flat:
        cls_base.append(offset)
        offset += int(t.numel())
    img_base = offset
    offset += int(img_flat.numel())
    meta_vals = [batch, img_base]
    for i in range(s):
        meta_vals += [
            coord_base[i],
            obj_base[i],
            cls_base[i],
            l_i[i],
            lprime_i[i],
            hw_list[i][1],
            hw_list[i][0],
        ]
    data = torch.cat(coord_flat + obj_flat + cls_flat + [img_flat])
    meta_t = torch.tensor(meta_vals, dtype=torch.int64, device=device)
    return data, meta_t


def run(
    x,
    biases,
    boxes=3,
    coords=4,
    classes=80,
    relative=True,
    obj_threshold=0.5,
    score_threshold=0.5,
    iou_threshold=0.45,
    pre_nms_topn=512,
    post_nms_topn=512,
    N=10,
    resize_origin_img_to_net=False,
    out_box_dim=3,
    *,
    feat_hw=None,
    num_inputs=None,
):
    """公开入口：YOLO V3 检测后处理（输入仅 x），返回 (box_out, box_out_num)。"""
    if num_inputs is not None:
        if N != 10 and N != num_inputs:
            raise ValueError("N and num_inputs disagree")
        N = num_inputs
    (s, boxes, classes, pre_nms_topn, post_nms_topn, out_box_dim, dtype, batch) = (
        _validate_common(
            x,
            biases,
            boxes,
            coords,
            classes,
            relative,
            obj_threshold,
            score_threshold,
            iou_threshold,
            pre_nms_topn,
            post_nms_topn,
            N,
            resize_origin_img_to_net,
            out_box_dim,
        )
    )
    coords_t, objs_t, clss_t, img, hws, hw_list = _prepare_scales(
        x, s, boxes, classes, batch, dtype, feat_hw
    )
    l_i = [int(t.shape[2]) for t in coords_t]
    lprime_i = [int(t.shape[1]) for t in objs_t]
    device = x[0].device
    data, meta_t = _build_meta_and_data(
        x, coords_t, objs_t, clss_t, img, s, batch, l_i, lprime_i, hw_list
    )
    biases_t = torch.tensor([float(v) for v in biases], dtype=dtype, device=device)

    p_top = post_nms_topn
    if out_box_dim == 3:
        box_out = torch.zeros((batch, 6, p_top), dtype=dtype, device=device)
    else:
        box_out = torch.zeros((batch, 6 * p_top), dtype=dtype, device=device)
    box_out_num = torch.zeros((batch, 8), dtype=torch.int32, device=device)

    m_cap = boxes * sum(hws)
    decoded = torch.empty((batch * m_cap * 5,), dtype=dtype, device=device)
    topk_score = torch.empty((batch * pre_nms_topn,), dtype=dtype, device=device)
    topk_box = torch.empty((batch * pre_nms_topn * 4,), dtype=dtype, device=device)
    scale_info = torch.empty((4 * s,), dtype=torch.int64, device=device)
    kept = torch.empty((batch * 6 * p_top,), dtype=dtype, device=device)

    dt = _TORCH_TO_DSL[dtype]
    compiled = _compile(
        s,
        boxes,
        classes,
        pre_nms_topn,
        p_top,
        out_box_dim,
        resize_origin_img_to_net,
        dt,
        float(obj_threshold),
        float(score_threshold),
        float(iou_threshold),
        batch,
    )
    compiled(
        data,
        meta_t,
        biases_t,
        decoded,
        topk_score,
        topk_box,
        scale_info,
        kept,
        box_out.reshape(-1),
        box_out_num.reshape(-1),
    )
    return box_out, box_out_num


def build_program(
    x,
    biases,
    boxes=3,
    coords=4,
    classes=80,
    relative=True,
    obj_threshold=0.5,
    score_threshold=0.5,
    iou_threshold=0.45,
    pre_nms_topn=512,
    post_nms_topn=512,
    N=10,
    resize_origin_img_to_net=False,
    out_box_dim=3,
    *,
    feat_hw=None,
    num_inputs=None,
):
    """按 Host 参数构建（并缓存）与本次调用对应的编译程序。"""
    if num_inputs is not None:
        if N != 10 and N != num_inputs:
            raise ValueError("N and num_inputs disagree")
        N = num_inputs
    (s, boxes, classes, pre_nms_topn, post_nms_topn, out_box_dim, dtype, batch) = (
        _validate_common(
            x,
            biases,
            boxes,
            coords,
            classes,
            relative,
            obj_threshold,
            score_threshold,
            iou_threshold,
            pre_nms_topn,
            post_nms_topn,
            N,
            resize_origin_img_to_net,
            out_box_dim,
        )
    )
    _prepare_scales(x, s, boxes, classes, batch, dtype, feat_hw)
    dt = _TORCH_TO_DSL[dtype]
    return _compile(
        s,
        boxes,
        classes,
        pre_nms_topn,
        post_nms_topn,
        out_box_dim,
        resize_origin_img_to_net,
        dt,
        float(obj_threshold),
        float(score_threshold),
        float(iou_threshold),
        batch,
    )


@export("yolo_v3_detection_output_v2")
def export_operator():
    """发布 AOT Native 配置：2 dtype × S{1,3} × classes{1,80} × 缩放模式。"""
    for dt in (cbd.dtypes.float16, cbd.dtypes.float32):
        for s in (1, 3):
            for classes in (1, 80):
                for resize in (False, True):
                    _make_program(
                        s, 3, classes, 512, 512, 3, resize, dt, 0.5, 0.5, 0.45, 1
                    )


# 与公开入口对应（测试入口名为 run，operator / 算子名为同义别名）。
operator = run
yolo_v3_detection_output_v2 = run
