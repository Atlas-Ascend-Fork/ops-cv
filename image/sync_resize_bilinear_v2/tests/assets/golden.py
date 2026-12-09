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

"""TTK golden for SyncResizeBilinearV2 (2D bilinear + sync W 分片语义, NCHW/NHWC 双格式).

标杆实现: 本算子的 sync 语义 —— ori_image_size 全局 scale、src/dst_start_w W 窗口
偏移、负值/边缘钳位 —— 无同语义竞品算子 (torch 的 upsample_bilinear2d 与 TF 的
ResizeBilinear 均只支持独立尺寸缩放, 无全局 scale + 窗口平移), 按仓规范退化为
**torch 小算子拼接**: 坐标/钳位用 arange + 算术 + clamp 复刻, 四邻取值用
index_select, 加权求和按 kernel 表达式逐项一致。全程禁用 numpy 计算接口,
仅 torch.from_numpy 入 / .numpy() 出做容器转换 (TTK kernel 流程 golden 的
numpy 入/出契约, 见 ttk-how-write-plugin)。普通场景计算全程 float32, 与 kernel
的舍入链逐位对齐 (scale 用 float32 除法复刻 tiling 的 float 字段); Promote 模式下
框架把 golden 输入抬到 float64 时按 float64 计算, 以保留升精度参考。输出 cast 回
输入 dtype。

kernel 语义逐条复刻 (op_kernel/arch35/sync_resize_bilinear_v2_simt_nchw.h:109-147;
NHWC 分支 simt_nhwc.h 同构, 由 golden 入口 permute 统一到 NCHW 内核):
  * scale (tiling arch35.cpp:293-324): align_corners=False 时 effSrc/effDes,
    True 且 effDes>1 时 (effSrc-1)/(effDes-1); effSrc 取 ori_image_size 属性
    (2 元素才生效, 空回退 x 本地 H/W), effDes 取 size 张量值 (空回退 y 本地
    H/W); effDes 含 0 (空输出) 时 scale 恒 1.0; 普通场景 float32 除法, 与 tiling
    float 字段的舍入链一致 (Promote 模式按 float64 计算)。
  * wOffsetFp (simt_nchw.h:194-196): dst_start_w*scaleW - src_start_w, float32
    链; 仅 W 方向叠加, H 方向不分片 (本地 H 即全局 H)。
  * 坐标 (simt_nchw.h:109-117): halfPixel 时 (i+0.5)*scale-0.5, 否则 i*scale;
    W 坐标算完基础式后再 += wOffsetFp (与 kernel origWidth_ += wOffsetFp 同序)。
  * 钳位 (simt_nchw.h:118-137): 负坐标先钳 0; left/top=floor、right/bottom=ceil,
    再 min(src-1); delta = orig - floor(orig) 不按上限钳位 —— 超界时四邻退化为
    同一像素, 权重 (1-d)+d 恒为 1, 结果恒为边缘值, 与 kernel 一致。
  * 加权 (simt_nchw.h:146-147): y = (1-dy)*((1-dx)*LT + dx*RT) +
    dy*((1-dx)*LB + dx*RB), 表达式顺序与 kernel 逐项一致。

格式约定 (惯例出处: image/crop_and_resize/tests/assets/golden.py):
  * TTK 通过 **kwargs 将 csv 的 input_formats 列传入 golden;
  * input_formats 首个条目为 NCHW 时, x 为 (n, c, h, w), 计算后返回同排布 NCHW;
  * NHWC/ND (或 input_formats 缺省/为空) 时, x 为 (n, h, w, c), 内部 permute 成
    NCHW 复用同一计算内核, 结果再 permute 回 (n, ho, wo, c) 返回 —— 本算子 kernel
    的坐标/钳位/偏移数学与排布无关 (simt_nhwc.h 与 simt_nchw.h 同构), 故 y 与 x
    始终同排布。

形状约定: split_size 属性有效 (2 元素) 时 y=[n,c,splitH,splitW] (本地输出窗口,
dst_start_w 为其在全局输出中的 W 起点); 缺省/非 2 元素时回退 y=[n,c,sizeH,sizeW]
(全宽输出)。x 为本地源窗口, kernel 只读本地 x, 越界坐标由钳位落回本地范围。

third_party: torch 类形态实现, 与 golden 共用同一拼接内核。远端 XPU 执行契约
(ttk core_modules/common/xpu/binding.py invoke_third_party): __init__/__call__
双阶段均从 输入+属性 池按名绑定; 类形态由 server 注入 input_formats 元信息
(ttk/remote/server/executor.py _compose_kwargs, 仅类形态注入); __call__ 收到的
x/size 已是框架转换后的 torch.Tensor (可能位于竞品 GPU), 索引张量按 x.device
创建, CPU/GPU 双端可用。

历史说明: 本文件最初为 NumPy kernel 转写标杆 (float64 逐点循环), 按仓规范收编为
torch 小算子拼接 (禁用 numpy 接口), 数值语义不变, 计算精度由 float64 转为与
kernel 一致的 float32 舍入链。
"""

import torch


# ---------------------------------------------------------------- 辅助
def _pair_or_none(value):
    """2 元素序列视为有效并返回 (int, int); None/[]/长度≠2 一律返回 None.

    对齐 host 侧"2 元素才生效"的判定: ori_image_size/split_size 属性仅当
    GetSize()==2 时生效 (sync_resize_bilinear_v2_tiling_arch35.cpp Init),
    size 张量仅当 shape size==2 时生效 (SetGlobalSize)。容器转换走
    torch.as_tensor (兼容 numpy 数组 / python list / torch 张量三种来源,
    golden 与 third_party 通路统一), 不使用 numpy 接口。
    """
    if value is None:
        return None
    try:
        seq = torch.as_tensor(value).reshape(-1).tolist()
    except (TypeError, ValueError, RuntimeError):
        return None
    if len(seq) != 2:
        return None
    return int(seq[0]), int(seq[1])


def _is_nchw_input(input_formats):
    """判断 x 输入格式 (首个条目) 是否为 NCHW.

    惯例来源: image/crop_and_resize/tests/assets/golden.py 的同名辅助函数 ——
    TTK 通过 **kwargs 向 golden 传入 csv 的 input_formats 等列; 此处兼容
    str / list 两种传入形式, formats 缺省或为空时视为非 NCHW (按 NHWC/ND 语义
    处理)。third_party 类形态同样经 kwargs 收到该列 (server 端 _compose_kwargs
    仅对类形态注入)。
    """
    if not input_formats:
        return False
    if isinstance(input_formats, str):
        x_format = input_formats
    else:
        try:
            x_format = input_formats[0]
        except (TypeError, IndexError, KeyError):
            return False
    return str(x_format).strip().upper() == "NCHW"


class SyncResizeBilinearV2TestSpec:
    """TestSpec golden for SyncResizeBilinearV2."""

    @staticmethod
    def _sync_core(
        x_t,
        size,
        *,
        align_corners=False,
        half_pixel_center=False,
        ori_image_size=None,
        split_size=None,
        src_start_w=0,
        dst_start_w=0,
    ):
        """sync_resize_bilinear_v2 NCHW 计算内核 (torch 小算子拼接, float32).

        x_t: (n, c, hi, wi) float32 torch.Tensor (任意 device);
        size: [sizeH, sizeW] size 张量值 (全局输出尺寸, numpy/torch/list 均可);
        ori_image_size: [oriH, oriW] 全局源图尺寸, None/[] 时回退 x 本地 H/W;
        split_size: [yH, yW] y 本地输出窗口, None/[] 时回退 size;
        src_start_w/dst_start_w: x/y 窗口在全局图中的 W 列起点。
        返回 (n, c, yH, yW) float32 torch.Tensor。计算逻辑与输入排布解耦:
        NHWC 输入由调用方 permute 成 NCHW 后复用本内核, 结果再转回。
        """
        if x_t.dim() != 4:
            raise AssertionError("SyncResizeBilinearV2 expects a 4-D NCHW input")
        _, _, hi, wi = x_t.shape

        # ---- 属性有效性 (对齐 host 侧"2 元素才有效"的判定) ----
        size_v = _pair_or_none(size)  # 全局输出尺寸 (size 张量值)
        ori_v = _pair_or_none(ori_image_size)  # 全局源图尺寸 (ori_image_size 属性)
        split_v = _pair_or_none(split_size)  # y 本地输出窗口 (split_size 属性)

        # ---- y 本地形状: split_size 有效用 split_size, 否则用 size ----
        if split_v is not None:
            y_h, y_w = split_v
        elif size_v is not None:
            y_h, y_w = size_v
        else:
            raise AssertionError("size 与 split_size 均无效, 无法确定输出形状")

        # ---- 全局 scale 尺寸 (tiling arch35.cpp:293-296): H 方向不分片 ----
        eff_sh, eff_sw = ori_v if ori_v is not None else (hi, wi)
        eff_dh, eff_dw = size_v if size_v is not None else (y_h, y_w)

        dev = x_t.device
        # 计算精度跟随输入 dtype：普通(float32)场景复刻 kernel float 链；Promote 模式下框架把
        # golden 输入抬到 float64 时按 float64 计算，保留升精度参考（否则升精度参考被压回 float32）。
        cdt = (
            x_t.dtype if x_t.dtype in (torch.float32, torch.float64) else torch.float32
        )

        def _t(value):
            return torch.tensor(value, dtype=cdt, device=dev)

        # ---- scale (tiling arch35.cpp:302-324)：按计算精度除法，空输出恒 1.0 ----
        if eff_dh > 0 and eff_dw > 0:
            scale_h = _t(float(eff_sh)) / _t(float(eff_dh))
            scale_w = _t(float(eff_sw)) / _t(float(eff_dw))
            if align_corners:
                if eff_dh > 1:
                    scale_h = _t(float(eff_sh - 1)) / _t(float(eff_dh - 1))
                if eff_dw > 1:
                    scale_w = _t(float(eff_sw - 1)) / _t(float(eff_dw - 1))
        else:
            scale_h = _t(1.0)
            scale_w = _t(1.0)

        # ---- W 窗口偏移 (simt_nchw.h:194-196): dstStartW*scaleW - srcStartW ----
        w_offset = _t(float(dst_start_w)) * scale_w - _t(float(src_start_w))

        # ---- 坐标 (simt_nchw.h:109-117): halfPixel 仅由属性决定, W 后叠偏移 ----
        oh = torch.arange(y_h, dtype=cdt, device=dev)
        ow = torch.arange(y_w, dtype=cdt, device=dev)
        if half_pixel_center:
            orig_h = (oh + 0.5) * scale_h - 0.5
            orig_w = (ow + 0.5) * scale_w - 0.5
        else:
            orig_h = oh * scale_h
            orig_w = ow * scale_w
        orig_w = orig_w + w_offset

        # ---- 负坐标先钳 0 (simt_nchw.h:118-123), 再算 floor/ceil 与 delta ----
        orig_h = orig_h.clamp_min(0.0)
        orig_w = orig_w.clamp_min(0.0)

        top = orig_h.floor().to(torch.int64).clamp_(0, hi - 1)
        bottom = orig_h.ceil().to(torch.int64).clamp_(0, hi - 1)
        left = orig_w.floor().to(torch.int64).clamp_(0, wi - 1)
        right = orig_w.ceil().to(torch.int64).clamp_(0, wi - 1)
        # delta 不按上限钳位 (simt_nchw.h:130/137): 超界时四邻同一像素, 权重自然抵消
        dy = (orig_h - orig_h.floor()).view(1, 1, y_h, 1)
        dx = (orig_w - orig_w.floor()).view(1, 1, 1, y_w)

        # ---- 四邻取值: H/W 轴各自 index_select (与排布无关的 gather) ----
        rows_t = x_t.index_select(2, top)
        rows_b = x_t.index_select(2, bottom)
        lt = rows_t.index_select(3, left)
        rt = rows_t.index_select(3, right)
        lb = rows_b.index_select(3, left)
        rb = rows_b.index_select(3, right)

        # ---- 加权和 (simt_nchw.h:146-147): 表达式顺序与 kernel 逐项一致 ----
        return (1.0 - dy) * ((1.0 - dx) * lt + dx * rt) + dy * (
            (1.0 - dx) * lb + dx * rb
        )

    @staticmethod
    def _run(
        x,
        size,
        *,
        align_corners,
        half_pixel_centers,
        ori_image_size,
        split_size,
        src_start_w,
        dst_start_w,
        input_formats,
    ):
        """golden / third_party 共用入口: 排布路由 + dtype 保持 + NCHW 内核.

        x: NCHW 为 (n, c, hi, wi); NHWC/ND/缺省为 (n, hi, wi, c); numpy 数组或
        torch 张量均可。返回与 x 同排布、同 dtype 的 torch 张量 (NCHW 或 NHWC)。
        """
        is_nchw = _is_nchw_input(input_formats)
        x_t = x if isinstance(x, torch.Tensor) else torch.from_numpy(x)
        if x_t.dim() != 4:
            raise AssertionError("SyncResizeBilinearV2 expects a 4-D input")
        in_dtype = x_t.dtype
        # 保留 Promote(框架把 golden 输入抬到 float64) 的高精度；普通场景按 float32 复刻 kernel 舍入链。
        compute_dtype = torch.float64 if x_t.dtype == torch.float64 else torch.float32
        x_t = x_t.to(compute_dtype)
        if not is_nchw:
            # NHWC/ND: (n, h, w, c) -> (n, c, h, w)
            x_t = x_t.permute(0, 3, 1, 2).contiguous()
        y_t = SyncResizeBilinearV2TestSpec._sync_core(
            x_t,
            size,
            align_corners=align_corners,
            half_pixel_center=bool(half_pixel_centers),
            ori_image_size=ori_image_size,
            split_size=split_size,
            src_start_w=src_start_w,
            dst_start_w=dst_start_w,
        )
        if in_dtype != torch.float32:
            y_t = y_t.to(in_dtype)
        if not is_nchw:
            # (n, c, yh, yw) -> (n, yh, yw, c), y 与 x 同排布
            y_t = y_t.permute(0, 2, 3, 1).contiguous()
        return y_t

    @staticmethod
    def golden(
        x,
        size,
        *,
        align_corners=False,
        half_pixel_centers=False,
        ori_image_size=None,
        split_size=None,
        src_start_w=0,
        dst_start_w=0,
        **kwargs,
    ):
        """sync_resize_bilinear_v2 前向标杆入口 (NCHW/NHWC 双格式路由).

        x: NCHW 为 (n, c, hi, wi); NHWC/ND/缺省为 (n, hi, wi, c);
        size: [sizeH, sizeW] size 张量值 (全局输出尺寸); 其余参数见 _sync_core。
        kwargs: TTK 透传 csv 列, 其中 input_formats 决定 x 排布 (惯例出处
        image/crop_and_resize/tests/assets/golden.py)。
        返回 [y], 与 x 同排布、同 dtype (收窄后 x/y 仅 float32)。
        """
        y_t = SyncResizeBilinearV2TestSpec._run(
            x,
            size,
            align_corners=align_corners,
            half_pixel_centers=half_pixel_centers,
            ori_image_size=ori_image_size,
            split_size=split_size,
            src_start_w=src_start_w,
            dst_start_w=dst_start_w,
            input_formats=kwargs.get("input_formats"),
        )
        return [y_t.numpy()]

    # -- third_party — torch 小算子拼接 (与 golden 共用内核, XPU 双端可用) --
    class TorchThirdPartyImpl:
        """third_party torch 实现: __call__ 收框架转换后的 torch.Tensor.

        invoke_third_party 契约 (ttk .../common/xpu/binding.py): __init__/__call__
        双阶段均从 输入+属性 池按名绑定, 类形态由 server 注入 input_formats
        (executor.py _compose_kwargs)。__call__ 签名与 golden 一致, 逐参绑定;
        索引张量按 x.device 创建, 竞品 GPU 上直接执行。
        """

        def __init__(self, **kwargs):
            # 属性逐参经 __call__ 绑定, 此处无需状态
            pass

        def __call__(
            self,
            x,
            size,
            *,
            align_corners=False,
            half_pixel_centers=False,
            ori_image_size=None,
            split_size=None,
            src_start_w=0,
            dst_start_w=0,
            **kwargs,
        ):
            y_t = SyncResizeBilinearV2TestSpec._run(
                x,
                size,
                align_corners=align_corners,
                half_pixel_centers=half_pixel_centers,
                ori_image_size=ori_image_size,
                split_size=split_size,
                src_start_w=src_start_w,
                dst_start_w=dst_start_w,
                input_formats=kwargs.get("input_formats"),
            )
            return [y_t]

    third_party = {
        "torch": TorchThirdPartyImpl,
    }

    # x/y 收窄后仅支持 float32, 只保留 float32 容差条目
    tolerance = {
        "float32": {"standard": "mix_tolerance"},
    }


__spec__ = {
    "sync_resize_bilinear_v2": "SyncResizeBilinearV2TestSpec",
}
