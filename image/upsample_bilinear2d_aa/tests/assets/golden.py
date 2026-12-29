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

"""Golden for upsample_bilinear2d_aa — 2D bilinear resize with antialias (TTK TestSpec).

三个入口 (用例见 tests/st/arch35/*.csv):
  * ``upsample_bilinear2d_aa``                   —— kernel 路径, numpy 入/出, 属性名跟随 upsample_bilinear2d_aa_def.cpp
  * ``aclnnUpsampleBilinear2dAA``                —— aclnn 路径, torch 入/出, 形参跟随 aclnn C 头 (camelCase)
  * ``torch.ops.aten._upsample_bilinear2d_aa``   —— e2e 路径, torch_npu 适配到 aclnnUpsampleBilinear2dAA, 形参跟随 ATen schema

数学口径 (ATen 与 NPU kernel 一致, PIL/Keys 抗锯齿窗口, 可分离, 逐轴):
    scale    = in/out (align_corners 时为 (in-1)/(out-1), out==1 时为 0)
    support  = max(scale, 1)          invscale = scale > 1 ? 1/scale : 1
    center   = (dst + 0.5) * scale    两种 align_corners 取值都用该式 (kernel SimtCompute 与 ATen 一致)
    窗口     = [max(0, floor(center - support + 0.5)), min(in, floor(center + support + 0.5)))
    权重     = triangle((src + 0.5 - center) * invscale) = max(0, 1 - |t|), 逐 dst 归一化
文件内 fp64 实现已与 ATen 逐点核对 (torch 2.10.0+cpu, 放大/缩小/恒等/align_corners/非整数/out_h==1/
1x1 等 28 组形状, 最差 rel 2.1e-13)。

scales 单位 (两条通路不同, 这是本文件最容易出错的地方):
  * aclnn ``scalesH/scalesW`` 与 ATen ``scales_h/scales_w``: OUT/IN (放大倍数), 内部取 1/scale 作为 in/out;
    aclnn_upsample_bilinear2d_aa.cpp 的 ``realScalesH = 1.0 / scalesH`` 即此。
  * kernel IR 属性 ``scales_h/scales_w``: IN/OUT —— arch35 tiling ``ComputeScalesSupportValues`` 与 910b
    ``compute_scale_value`` 都把属性值直接当作 in/out 使用, 与架构无关; 故喂给 ATen 前取倒数。

竞品与比对口径: PyTorch 的 ``aten::_upsample_bilinear2d_aa`` (CPU/CUDA) 是本算子的直接竞品,
torch_npu 在 NPU 上也把 ``F.interpolate(mode="bilinear", antialias=True)`` 落到本算子。按 TTK
浮点计算类算子规范, 有竞品时比对标准取 **cross_check** (NPU 输出 vs 三方 torch 输出, L1),
``third_party`` 的 torch provider 即 ``torch.ops.aten._upsample_bilinear2d_aa``。文件内 golden
(同为 ATen, 命中其缺陷时改走文件内 fp64 实现) 作为 cross_check 的 CPU 腿, 用于旁路 ULP 统计,
并供离线 / 无 XPU 时 ``--golden-mode Enable`` 使用。

ATen CPU 实现 (torch 2.10.0+cpu) 的四条已知限制。golden 命中时**确定性**改走文件内 fp64 实现
(不捕获异常回退); 三方 provider 对第 1 条用转置调用的方式仍然拿到正确的竞品输出, 第 2、3 条
(均不满足接口约束 ``outputSize = floor(input * scales)``, 用例不构造) 则拒绝并说明:
  1. ``out_w == 1 && out_h != in_h``: H 方向塌缩 (所有行相同, (8,16)->(5,1) 与 fp64 参考 rel=19.7);
     NPU kernel 逐行独立求 center, 不受影响。AA 对 H/W 可分离且逐轴独立, 故三方 provider 在
     ``out_w == 1`` 时把输入 H/W 转置、输出尺寸与 scales 对调后调 ATen (``out_h == 1`` 的对偶
     场景 ATen 正确), 再转置回来。
  2. 输入与输出同尺寸的轴上**忽略**显式 scales (直接拷贝)。本交付目标 RegBase(950/960) kernel 只在
     ``isDataCopy`` (H/W 同尺寸 **且** scale≈1) 时拷贝, 否则按显式 scale 计算, 故 golden 按 RegBase
     语义走 fp64 实现。该组合不满足接口约束 ``outputSize = floor(input * scales)``, 用例不构造;
     910b kernel (``compute_scale_value``: out_size == input_size -> 1) 的行为与 ATen 相同。
  3. scales 与 outputSize 矛盾、把窗口整体推出输入范围时越界读 ((6,2)->(51,1676) scales=(2.6,2.5):
     NaN 且多次运行 md5 不同, 或直接 SIGSEGV)。kernel 通路 (arch35) 不会拒绝它, 设备对窗口外
     位置输出 0, fp64 参考同样为 0。
  4. CPU 不 dispatch fp16/bf16 (NotImplementedError "compute_index_ranges_weights"): 先抬 fp32
     (kernel 以 float 累加), 结果回原 dtype。

dtype 口径: 入参统一按 fp32 计算 (含 ttk 升精度后的 fp64 入参, 见 ``_demote_promoted``), 与同族
``upsample_bicubic2d_aa`` 一致; fp64 回退分支内部以 fp64 累加后降到 fp32, 偏严不偏松。
"""

import numpy as np
import torch

__spec__ = {
    "upsample_bilinear2d_aa": "UpsampleBilinear2dAATestSpec",
    "aclnnUpsampleBilinear2dAA": "AclnnUpsampleBilinear2dAATestSpec",
    "torch.ops.aten._upsample_bilinear2d_aa": "E2eUpsampleBilinear2dAATestSpec",
}

_ACLNN_FORMATS = ("ND", "NCHW")
_NP_TO_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _to_torch(x):
    """numpy -> torch; ml_dtypes bfloat16 经 uint16 位视图转换 (torch 不接收 numpy bf16)。"""
    if str(x.dtype) == "bfloat16":
        return torch.from_numpy(np.ascontiguousarray(x).view(np.uint16)).view(
            torch.bfloat16
        )
    return torch.from_numpy(np.ascontiguousarray(x))


def _to_numpy(t, orig_dtype):
    """torch -> numpy, 按 orig_dtype 还原 (bfloat16 经 uint16 位视图)。"""
    if orig_dtype == "bfloat16":
        from ml_dtypes import bfloat16 as np_bf16

        return t.contiguous().view(torch.uint16).cpu().numpy().view(np_bf16)
    return t.cpu().numpy()


def _normalize_output_size(output_size):
    """output_size / outputSize (list, tuple, ndarray, tensor, int) -> (out_h, out_w)。"""
    if output_size is None:
        raise ValueError("output_size attr is required for upsample_bilinear2d_aa")
    if torch.is_tensor(output_size):
        output_size = output_size.detach().cpu().reshape(-1).tolist()
    if isinstance(output_size, (int, np.integer)):
        return int(output_size), int(output_size)
    if isinstance(output_size, np.ndarray):
        output_size = output_size.flatten().tolist()
    vals = [int(v) for v in output_size]
    if len(vals) == 1:
        return vals[0], vals[0]
    if len(vals) != 2:
        raise ValueError(f"output_size must hold 2 elements, got {output_size!r}")
    return vals[0], vals[1]


def _opt_scale(v):
    """OUT/IN scale -> float; None / <=0 表示未指定 (退回 in/out)。接受 tensor / numpy 标量。"""
    if v is None:
        return None
    if torch.is_tensor(v):
        v = v.reshape(-1)[0].item() if v.numel() else None
        if v is None:
            return None
    s = float(v)
    return s if s > 0.0 else None


def _ir_scales(scales_h, scales_w, align_corners):
    """kernel IR 属性 (IN/OUT) -> ATen 语义 (OUT/IN = 1/attr); align_corners 时两者都忽略 scales。"""
    if align_corners:
        return None, None
    s_h, s_w = _opt_scale(scales_h), _opt_scale(scales_w)
    return (None if s_h is None else 1.0 / s_h), (None if s_w is None else 1.0 / s_w)


def _demote_promoted(value):
    """把 ttk 升精度产生的 float64 入参降回 float32 (文件内 golden 的 CPU 腿口径)。

    ``--golden-mode Promote`` 下 ttk 会把 golden 入参抬一档 (DTYPE_PROMOTE_MAP), 但本算子内核以
    fp32 累加, fp64 口径量到的是 fp32 累加误差本身而非实现偏差 (同族 upsample_bicubic2d_aa 实测
    matched_ratio 0.69~0.99, 降回 fp32 后为 1.0)。本算子用例表不声明 float64 输入, float64 只可能
    来自升精度, 故按 dtype 判定。
    """
    if torch.is_tensor(value):
        return value.float() if value.dtype == torch.float64 else value
    arr = np.asarray(value)
    return arr.astype(np.float32) if arr.dtype == np.float64 else value


def _aclnn_format(kwargs):
    """aclnn/e2e 首输入 format: 本地 golden 注入 tensor_formats, 远端三方注入 input_formats, 都读。"""
    for key in ("tensor_formats", "input_formats"):
        fmts = kwargs.get(key)
        if not fmts:
            continue
        if isinstance(fmts, str):
            return fmts.strip().upper()
        for v in fmts:
            if v:
                return str(v).strip().upper()
    return "ND"


# ----------------------------------------------------------------- fp64 独立实现 (三角滤波 AA)
def _aa_axis_tables(in_size, out_size, align_corners, scale):
    """逐 dst 的 (源下标, 归一化权重) 表; scale 为 ATen 语义的 OUT/IN, None 表示按 in/out 推导。"""
    if align_corners:
        ratio = (in_size - 1.0) / (out_size - 1.0) if out_size > 1 else 0.0
    elif scale is not None:
        ratio = 1.0 / float(scale)
    else:
        ratio = in_size / out_size
    support = ratio if ratio >= 1.0 else 1.0
    invscale = 1.0 / ratio if ratio > 1.0 else 1.0
    tables = []
    for dst in range(out_size):
        center = (dst + 0.5) * ratio
        x_min = max(0, int(np.floor(center + 0.5 - support)))
        x_max = min(in_size, int(np.floor(center + 0.5 + support)))
        idx = np.arange(x_min, max(x_min, x_max), dtype=np.int64)
        w = np.maximum(0.0, 1.0 - np.abs((idx + 0.5 - center) * invscale))
        total = w.sum()
        tables.append((idx, w / total if total != 0.0 else w))
    return tables


def _aa_window_out_of_range(in_h, in_w, out_h, out_w, align_corners, s_h, s_w):
    """显式 scales 把某个 dst 的窗口整体推出输入范围 (无任何源像素贡献) 时为 True。"""
    for in_size, out_size, s in ((in_h, out_h, s_h), (in_w, out_w, s_w)):
        for idx, w in _aa_axis_tables(in_size, out_size, align_corners, s):
            if idx.size == 0 or float(w.sum()) == 0.0:
                return True
    return False


def _upsample_bilinear2d_aa_nchw(x, out_h, out_w, align_corners, s_h, s_w):
    """文件内 fp64 参考 (NCHW numpy -> fp64 numpy)。稀疏权重表稠密化后做两次矩阵乘:
    mid = x @ Ww^T (W 方向), y = Wh @ mid (H 方向), 与逐窗口累加求和项完全相同。"""
    n, c, in_h, in_w = x.shape
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))

    def _dense(tables, in_size, out_size):
        m = torch.zeros((out_size, in_size), dtype=torch.float64)
        for dst, (idx, w) in enumerate(tables):
            if idx.size:
                m[dst, torch.from_numpy(idx)] = torch.from_numpy(
                    np.ascontiguousarray(w, dtype=np.float64)
                )
        return m

    ww = _dense(_aa_axis_tables(in_w, out_w, align_corners, s_w), in_w, out_w)
    wh = _dense(_aa_axis_tables(in_h, out_h, align_corners, s_h), in_h, out_h)
    y = torch.matmul(wh, torch.matmul(xt, ww.transpose(0, 1)))
    assert tuple(y.shape) == (n, c, out_h, out_w)
    return y.numpy()


def _aten_untrusted(in_h, in_w, out_h, out_w, align_corners, s_h, s_w):
    """ATen 在该参数下不可作标杆 (模块 docstring 第 1~3 条)。s_h/s_w 为 ATen 语义 (OUT/IN)。"""
    if out_w == 1:
        return True
    if (in_h == out_h and s_h is not None) or (in_w == out_w and s_w is not None):
        return True
    return _aa_window_out_of_range(in_h, in_w, out_h, out_w, align_corners, s_h, s_w)


def _aa_forward(t, out_h, out_w, align_corners, s_h, s_w):
    """统一计算核: t 为 NCHW fp32 torch 张量, s_h/s_w 为 ATen 语义 (OUT/IN, None=未指定)。
    返回 fp32 张量; ATen 可信时调 ATen, 否则走文件内 fp64 实现后降回 fp32。"""
    in_h, in_w = (int(v) for v in t.shape[-2:])
    if _aten_untrusted(in_h, in_w, out_h, out_w, align_corners, s_h, s_w):
        y = _upsample_bilinear2d_aa_nchw(
            t.numpy().astype(np.float64), out_h, out_w, align_corners, s_h, s_w
        )
        return torch.from_numpy(y).to(torch.float32)
    return torch.ops.aten._upsample_bilinear2d_aa(
        t.contiguous(), [out_h, out_w], bool(align_corners), s_h, s_w
    )


_TP_REJECT = (
    "aten::_upsample_bilinear2d_aa CPU 实现在该参数下不可作竞品标杆 (同尺寸轴忽略显式 scales / "
    "显式 scales 把窗口推出输入范围时越界读, 见 golden.py 模块 docstring); 两种组合均不满足接口约束 "
    "outputSize = floor(input * scales), 用例不应构造"
)


def _tp_aa_aten(x, oh, ow, align_corners, s_h, s_w, device):
    """third_party 共享核 (竞品 = torch ``aten::_upsample_bilinear2d_aa``, fp16/bf16 先抬 fp32)。

    ``out_w == 1`` 时 ATen 的 H 方向塌缩 (模块 docstring 第 1 条), 但 AA 对 H/W 可分离且逐轴独立,
    故把输入 H/W 转置、输出尺寸与 scales 对调后调用 ATen (对偶场景 ``out_h == 1`` ATen 正确),
    再把输出转置回来, 得到的仍是竞品的输出。其余 ATen 不可信的组合直接拒绝。
    """
    t = x if torch.is_tensor(x) else _to_torch(x)
    t = t.to(device or "cpu")
    orig = t.dtype
    if orig in (torch.float16, torch.bfloat16):
        t = t.to(torch.float32)
    in_h, in_w = (int(v) for v in t.shape[-2:])
    ac = bool(align_corners)
    if (in_h == oh and s_h is not None) or (in_w == ow and s_w is not None):
        raise NotImplementedError(_TP_REJECT)
    if _aa_window_out_of_range(in_h, in_w, oh, ow, ac, s_h, s_w):
        raise NotImplementedError(_TP_REJECT)
    if int(ow) == 1:
        y = torch.ops.aten._upsample_bilinear2d_aa(
            t.transpose(2, 3).contiguous(), [int(ow), int(oh)], ac, s_w, s_h
        )
        return y.transpose(2, 3).contiguous().to(orig)
    y = torch.ops.aten._upsample_bilinear2d_aa(
        t.contiguous(), [int(oh), int(ow)], ac, s_h, s_w
    )
    return y.contiguous().to(orig)


class UpsampleBilinear2dAATestSpec:
    """kernel 路径: golden(x, *, output_size, align_corners, scales_h, scales_w)。

    IR 属性 scales_h/scales_w 为 IN/OUT, 喂给 ATen 前取倒数; align_corners 时 kernel 与 ATen 均忽略 scales。
    """

    @staticmethod
    def golden(
        x, *, output_size, align_corners=False, scales_h=0.0, scales_w=0.0, **kwargs
    ):
        x = _demote_promoted(np.ascontiguousarray(x))
        if x.ndim != 4:
            raise ValueError(f"x must be 4-D NCHW, got shape {x.shape}")
        out_h, out_w = _normalize_output_size(output_size)
        orig_dtype = str(x.dtype)

        s_h, s_w = _ir_scales(scales_h, scales_w, align_corners)

        y = _aa_forward(
            _to_torch(x).to(torch.float32), out_h, out_w, align_corners, s_h, s_w
        )
        if orig_dtype == "bfloat16":
            return [_to_numpy(y.to(torch.bfloat16), orig_dtype)]
        return [y.to(_NP_TO_TORCH_DTYPE[orig_dtype]).numpy()]

    class ThirdPartyImpl:
        """ATen 适配器: 属性按 IR 定义名 (snake) 绑定; 输入张量形参必须逐字为算子原型的输入名
        ``input`` (ttk bind_params 按名绑定, 写成 x 会报 "parameter 'x' of __call__ has no value")。"""

        def __init__(
            self,
            *,
            output_size=None,
            align_corners=False,
            scales_h=0.0,
            scales_w=0.0,
            device=None,
            **kwargs,
        ):
            self.out_h, self.out_w = _normalize_output_size(output_size)
            self.align_corners = bool(align_corners)
            self.s_h, self.s_w = _ir_scales(scales_h, scales_w, self.align_corners)
            self.device = device or "cpu"

        def __call__(self, input, **kwargs):
            return [
                _tp_aa_aten(
                    input,
                    self.out_h,
                    self.out_w,
                    self.align_corners,
                    self.s_h,
                    self.s_w,
                    self.device,
                )
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = _TOLERANCE


class AclnnUpsampleBilinear2dAATestSpec:
    """aclnn 路径: golden(x, outputSize, alignCorners, scalesH, scalesW, out)。scalesH/scalesW 为 OUT/IN, 直通。"""

    @staticmethod
    def golden(x, outputSize, alignCorners, scalesH, scalesW, out=None, **kwargs):
        t = _demote_promoted(
            x.detach().cpu() if torch.is_tensor(x) else torch.as_tensor(x)
        )
        if t.dim() != 4:
            raise ValueError(
                f"aclnnUpsampleBilinear2dAA expects a 4-D NCHW input, got {tuple(t.shape)}"
            )
        fmt = _aclnn_format(kwargs)
        if fmt not in _ACLNN_FORMATS:
            raise ValueError(
                f"aclnnUpsampleBilinear2dAA only supports ND/NCHW format (aclnn CheckShape), got {fmt!r}"
            )

        out_h, out_w = _normalize_output_size(outputSize)
        orig_dtype = t.dtype
        ac = bool(alignCorners)
        s_h = None if ac else _opt_scale(scalesH)
        s_w = None if ac else _opt_scale(scalesW)

        y = _aa_forward(t.contiguous().to(torch.float32), out_h, out_w, ac, s_h, s_w)
        return [y.to(orig_dtype)]

    class ThirdPartyImpl:
        """ATen 适配器, 形参按 aclnn C 头命名 (ttk bind_params 按名绑定; 本算子首参名为 ``input``,
        属性为 camel ``outputSize``/``alignCorners``/``scalesH``/``scalesW``), 实例槽改名 impl。"""

        def __init__(self, *, device=None, **kwargs):
            self.device = device or "cpu"

        def __call__(impl, input, outputSize, alignCorners, scalesH, scalesW, **kwargs):
            oh, ow = _normalize_output_size(outputSize)
            ac = bool(alignCorners)
            return [
                _tp_aa_aten(
                    input,
                    oh,
                    ow,
                    ac,
                    None if ac else _opt_scale(scalesH),
                    None if ac else _opt_scale(scalesW),
                    impl.device,
                )
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = _TOLERANCE


class E2eUpsampleBilinear2dAATestSpec:
    """e2e 路径: golden(x, output_size, align_corners, scales_h, scales_w, out), 形参跟随 ATen schema。

    ATen 的 scales 即 OUT/IN, 直通; 注意 API 名带前导下划线 ``_upsample_bilinear2d_aa``。
    """

    @staticmethod
    def golden(
        x, output_size, align_corners, scales_h=None, scales_w=None, out=None, **kwargs
    ):
        t = _demote_promoted(
            x.detach().cpu() if torch.is_tensor(x) else torch.as_tensor(x)
        )
        if t.dim() != 4:
            raise ValueError(
                f"aten._upsample_bilinear2d_aa expects a 4-D NCHW input, got {tuple(t.shape)}"
            )

        out_h, out_w = _normalize_output_size(output_size)
        orig_dtype = t.dtype
        ac = bool(align_corners)
        s_h = None if ac else _opt_scale(scales_h)
        s_w = None if ac else _opt_scale(scales_w)

        y = _aa_forward(t.contiguous().to(torch.float32), out_h, out_w, ac, s_h, s_w)
        return [y.to(orig_dtype)]

    class ThirdPartyImpl:
        """ATen 适配器, 形参按 ATen schema 命名 (snake); 首参逐字为 self, 实例槽改名 impl。"""

        def __init__(self, *, device=None, **kwargs):
            self.device = device or "cpu"

        def __call__(
            impl,
            self,
            output_size,
            align_corners,
            scales_h=None,
            scales_w=None,
            **kwargs,
        ):
            oh, ow = _normalize_output_size(output_size)
            ac = bool(align_corners)
            return [
                _tp_aa_aten(
                    self,
                    oh,
                    ow,
                    ac,
                    None if ac else _opt_scale(scales_h),
                    None if ac else _opt_scale(scales_w),
                    impl.device,
                )
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = _TOLERANCE
