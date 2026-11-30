#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Golden / third_party / tolerance for upsample_trilinear3d_backward (TTK TestSpec).

注册入口（``__spec__`` 的 key 与 CSV ``op_name``/``api_name`` 精确匹配）：

* ``upsample_trilinear3d_backward``     - Kernel/GEIR 入口（numpy，参数跟随 def.cpp）
* ``aclnnUpsampleTrilinear3dBackward``  - ACLNN 入口（torch，参数跟随 GetWorkspaceSize 签名）

语义基准（fp32 坐标模型，与 950 SIMT kernel / 910b radio tensor 逐位对齐，含 INF/NAN）：

CANN 各实现（910b matmul radio、950 SIMT gather）的插值权重均以 **fp32** 承载与计算
（AICore 禁止 double 运算），因此坐标/λ 的声明语义基准是 fp32 而非 torch aten 的 fp64
accscalar。本 golden 与 third_party 采用与 kernel ``ComputeDimCoord`` 相同的 fp32 坐标模型：

1. 每维反向坐标（src 为 gradOut 下标，dstLen/srcLen 为 gradInput/gradOut 维长，
   backward scale = dstLen/srcLen 以 fp32 承载；alignCorners 时为 (dstLen-1)/(srcLen-1)，
   srcLen==1 时为 0；显式 scale 取 fp32(1/前向scale)，与 aclnn castScales 一致）：
   real = align ? src*scale : (src+0.5)*scale-0.5，非负截断，cap 到 dstLen
2. **整数落点吸附**（与 kernel 同款规则，双向对齐的的关键）：real 距最近整数
   <= (|real|+1)*2^-22 时吸附。fp32 乘法（含编译器 FMA 融合）在数学整数落点处可偏离
   数个 ULP（如 23*fp32(95/23)=95.00001），使 λ=0 项（INF*0=NAN）分类在两侧
   （FMA/非FMA、golden/kernel）归一；有理坐标到整数的真实距离 >= 1/(srcLen-1)，
   远大于阈值，不会误吸附。
3. i0 = floor(real)，i1 = (i0 < dstLen-1) ? i0+1 : i0；λ0 = 1-frac（指向 i0）、
   λ1 = frac（指向 i1）
4. 恒等维（gradOut 维长 == gradInput 维长）：i0 == i1 == src，λ0 = 1、λ1 = 0，
   两项累加均落在 src 上 —— INF 输入时输出为 NAN。
5. 命中目标的组合即使权重为 0 也累加（INF*0=NAN 落位），包括 real 截断到 0 的源点
   经 i1 命中 dst=1、右边界坍缩 i0==i1 的两项分别累加。
6. 有限值累加在 fp64 中进行（golden 侧提升精度，误差在 mix_tolerance rtol 内）；
   NaN/±INF 的分类与累加顺序无关，与 kernel 逐位一致。
"""

import numpy as np
import torch
import torch.nn.functional as _F

__spec__ = {
    "upsample_trilinear3d_backward": "UpsampleTrilinear3dBackwardTestSpec",
    "aclnnUpsampleTrilinear3dBackward": "AclnnUpsampleTrilinear3dBackwardTestSpec",
}

_SNAP_REL = np.float32(2.38e-7)  # ~2^-22，与 kernel ComputeDimCoord 的吸附阈值一致


def _np_to_torch(arr):
    """numpy -> torch，bit 级转换（bfloat16 经 uint16 view）。"""
    if torch.is_tensor(arr):
        return arr.detach().cpu()
    arr = np.asarray(arr)
    if str(arr.dtype) == "bfloat16":
        raw = np.ascontiguousarray(arr).view(np.uint16)
        return torch.from_numpy(raw).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(arr))


def _torch_to_np(t, orig_dtype):
    """torch -> numpy，恢复原始 dtype（bf16 经 uint16）。"""
    if str(orig_dtype) == "bfloat16":
        from ml_dtypes import bfloat16 as np_bf16

        return t.contiguous().view(torch.uint16).cpu().numpy().view(np_bf16)
    return t.contiguous().cpu().numpy()


def _bwd_scale_f32(src_len, dst_len, align_corners, bwd_attr_f32):
    """fp32 backward scale（与 tiling computeSingleScale 同款）。

    ``bwd_attr_f32``：显式 scale 的 fp32 反向值（aclnn castScales = fp32(1/前向scale)），
    None/<=0 表示未设置（size 模式按维长推导）。
    """
    if int(src_len) == int(dst_len):
        return np.float32(1.0)
    if align_corners:
        if int(src_len) <= 1:
            return np.float32(0.0)
        return np.float32(np.float32(dst_len - 1) / np.float32(src_len - 1))
    if bwd_attr_f32 is not None and float(bwd_attr_f32) > 0.0:
        return np.float32(bwd_attr_f32)
    return np.float32(np.float32(dst_len) / np.float32(src_len))


def _dim_coords(src_len, dst_len, align_corners, bwd_attr_f32, device="cpu"):
    """fp32 坐标模型（kernel ComputeDimCoord 逐位对齐，含整数落点吸附）。

    返回 (i0, i1, lam0, lam1)：i0/i1 为 int64 [src_len]，lam0/lam1 为 fp32 权重
    （lam0 指向 i0，lam1 指向 i1）。恒等维：i0 == i1 == src，lam = 1/0。
    """
    src_len = int(src_len)
    dst_len = int(dst_len)
    if src_len == dst_len:
        idx = torch.arange(src_len, dtype=torch.int64, device=device)
        ones = torch.ones(src_len, dtype=torch.float32, device=device)
        zeros = torch.zeros(src_len, dtype=torch.float32, device=device)
        return idx, idx.clone(), ones, zeros
    scale = _bwd_scale_f32(src_len, dst_len, align_corners, bwd_attr_f32)
    src = torch.arange(src_len, dtype=torch.float32, device=device)
    if align_corners:
        real = src * scale
    else:
        real = (src + np.float32(0.5)) * scale - np.float32(0.5)
    real = real.clamp_min_(np.float32(0.0)).clamp_max_(np.float32(dst_len))
    # 整数落点吸附（kernel 同款）：round-half-up + (|real|+1)*2^-22 阈值
    rint = torch.trunc(real + np.float32(0.5))
    snap_delta = (real - rint).abs_()
    snap_noise = (real + np.float32(1.0)) * _SNAP_REL
    # 下界保护(与 kernel ComputeDimCoord 同款): 大维度时最小真实小数部分
    # 1/(srcLen-1) 可比 3 ULP 更小, 收紧阈值防止真实非整数坐标被误吸附
    min_frac = np.float32(0.4 / max(src_len - 1, 1))
    snap_noise = torch.clamp(snap_noise, max=min_frac)
    real = torch.where(snap_delta <= snap_noise, rint, real)
    f0 = torch.trunc(real)
    i0 = f0.clamp_max_(dst_len - 1).long()
    frac = real - f0
    i1 = torch.where(i0 < dst_len - 1, i0 + 1, i0)
    return i0, i1, np.float32(1.0) - frac, frac


def _identity_mask(src_dhw, dst_dhw):
    """恒等维掩码：gradOut 维长 == gradInput 维长。"""
    return tuple(int(s) == int(d) for s, d in zip(src_dhw, dst_dhw))


def _attrs_to_bwd_f32(scales_fwd, src_dhw, dst_dhw, align_corners):
    """aclnn/IR 的前向 scale -> kernel 同款 fp32 反向 scale 元组（None=未设置）。"""
    out = []
    for ax in range(3):
        f = scales_fwd[ax]
        if src_dhw[ax] == dst_dhw[ax]:
            out.append(None)
            continue
        try:
            fv = float(f)
        except (TypeError, ValueError):
            fv = 0.0
        out.append(np.float32(1.0 / fv) if fv > 0.0 else None)
    return out


def _scatter_backward(g, dst_dhw, align_corners, bwd_attrs):
    """golden 核心：基于 index_put_(accumulate) 的显式 scatter 实现（fp32 坐标模型）。

    逐维构造 (i0, i1, lam0, lam1) 后枚举 8 个目标组合做 scatter-add；
    零权重组合不跳过（INF*0=NAN 语义与 kernel 一致），恒等维/右边界坍缩时
    i0 == i1 的两项分别累加。accumulate 在 fp64 中进行（有限值精度提升，
    NaN/±INF 分类与顺序无关）。
    """
    device = g.device
    n, c = int(g.shape[0]), int(g.shape[1])
    src_dhw = tuple(int(v) for v in g.shape[2:])
    out = torch.zeros(
        (n, c) + tuple(int(v) for v in dst_dhw), dtype=torch.float64, device=device
    )
    coords = [
        _dim_coords(
            src_dhw[ax], dst_dhw[ax], align_corners, bwd_attrs[ax], device=device
        )
        for ax in range(3)
    ]
    sd, sh, sw = src_dhw
    base = torch.arange(n, device=device).view(n, 1, 1, 1, 1) * (
        c * out.shape[2] * out.shape[3] * out.shape[4]
    ) + torch.arange(c, device=device).view(1, c, 1, 1, 1) * (
        out.shape[2] * out.shape[3] * out.shape[4]
    )
    d_off = out.shape[3] * out.shape[4]
    h_off = out.shape[4]
    # 逐 (d_src) 维度平面 scatter，控制索引张量规模
    gd = g.to(torch.float64)
    for cd in (0, 1):
        i_d, l_d = (
            (coords[0][0], coords[0][2]) if cd == 0 else (coords[0][1], coords[0][3])
        )
        for ch in (0, 1):
            i_h, l_h = (
                (coords[1][0], coords[1][2])
                if ch == 0
                else (coords[1][1], coords[1][3])
            )
            wd = l_d.view(1, 1, sd, 1, 1) * l_h.view(1, 1, 1, sh, 1)
            plane = gd * wd  # (n, c, sd, sh, sw) 逐元素 part 权重（INF*0=NAN 保留）
            for cw in (0, 1):
                i_w, l_w = (
                    (coords[2][0], coords[2][2])
                    if cw == 0
                    else (coords[2][1], coords[2][3])
                )
                vals = plane * l_w.view(1, 1, 1, 1, sw)
                if not torch.any(vals != 0):
                    continue
                dst_idx = (
                    base
                    + i_d.view(1, 1, sd, 1, 1) * d_off
                    + i_h.view(1, 1, 1, sh, 1) * h_off
                    + i_w.view(1, 1, 1, 1, sw)
                )
                out.view(-1).index_put_(
                    (dst_idx.reshape(-1),), vals.reshape(-1), accumulate=True
                )
    return out


def _check_tp_attrs(scales_fwd, src_dhw, dst_dhw):
    """third_party aten 路径的语料约束校验：interpolate 按 size 推导 scale，要求
    attr 为精确尺寸比（L0/L1 562/562 验证，生成器设计保证）。attr≠尺寸比时 ACLNN
    的 attr 优先语义无法用 interpolate 表达，显式拒绝而非静默算错（否则 b 与
    golden 产生 O(val·δλ) 级语义分歧，比值类判据分母失真）。"""
    for ax, v in enumerate(scales_fwd):
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 0.0
        if v > 0.0 and abs(v - src_dhw[ax] / dst_dhw[ax]) > 1e-6:
            raise ValueError(
                f"third_party aten path: scale {v} != size ratio "
                f"{src_dhw[ax]}/{dst_dhw[ax]}; attr-priority semantics unsupported"
            )


def _third_party_aten(g, dst_dhw, align_corners):
    """竞品参考模型：直接调用 torch aten 插值 API（F.interpolate + autograd 反传）。

    PyTorch 生态的真实竞品路径（fp32 原生坐标/累加）。实测与声明语义在全边界
    构型一致：053 退化 scale=0 / 恒等维 / len1 / 边界坍缩逐位相同，特殊值 Path A
    失配=0，有限值 ULP 级。**整数落点处 λ=0 分类为 aten 自身舍入路径（无 snap），
    不同后端（x86 CPU / XPU 服务器 CUDA opmath/FMA）在个别落点分歧**——实测
    XPU 端 009/020 用例因此 FAIL（b 的 INF 落位偏移 → special 掩码扩大 → 该位
    退化位精确比较）。故调用方必须净化非有限输入（§4.6 原则：第三方仅承担有限值
    旁证，NaN/±INF 模式权威在 t vs g）。g 需为 fp32；attr 约束由
    _check_tp_attrs 保证。
    """
    x = torch.zeros(
        g.shape[:2] + tuple(dst_dhw),
        dtype=torch.float32,
        device=g.device,
        requires_grad=True,
    )
    y = _F.interpolate(
        x, size=list(g.shape[2:]), mode="trilinear", align_corners=align_corners
    )
    y.backward(g)
    return x.grad.detach()


class UpsampleTrilinear3dBackwardTestSpec:
    """Kernel/GEIR 入口（参数跟随 upsample_trilinear3d_backward_def.cpp，不含输出）。

    * ``grad_output`` - numpy，(N, C, Sd, Sh, Sw)
    * ``output_size`` - ListInt，gradOut 空间维 [Sd, Sh, Sw]
    * ``input_size``  - ListInt，gradInput 完整 shape [N, C, D, H, W]
    * ``align_corners``/``scale_d``/``scale_h``/``scale_w`` - IR 属性，
      scale_* 为反向 scale（gradInput/gradOut，即 aclnn 的 castScales），<=0 表示未设置
    """

    def golden(
        grad_output,
        *,
        output_size=None,
        input_size=None,
        align_corners=False,
        scale_d=0.0,
        scale_h=0.0,
        scale_w=0.0,
        **kwargs,
    ):
        arr = np.asarray(grad_output)
        g = _np_to_torch(arr).to(torch.float64)
        src_dhw = tuple(int(v) for v in g.shape[2:])
        if input_size is None:
            raise ValueError("input_size is required to determine grad_input shape")
        dst_dhw = tuple(int(v) for v in list(input_size)[2:5])
        if output_size is not None:
            osz = [int(v) for v in np.asarray(output_size).reshape(-1)]
            if osz and tuple(osz) != src_dhw:
                raise ValueError(
                    f"output_size {osz} disagrees with grad_output spatial shape {src_dhw}"
                )
        # 反向 attr（fp32 承载）-> 前向 scale -> kernel 同款 fp32 反向元组
        bwd_attrs = []
        for ax, attr in enumerate((scale_d, scale_h, scale_w)):
            if src_dhw[ax] == dst_dhw[ax]:
                bwd_attrs.append(None)
            else:
                try:
                    a = float(attr)
                except (TypeError, ValueError):
                    a = 0.0
                bwd_attrs.append(np.float32(a) if a > 0.0 else None)
        out = _scatter_backward(g, dst_dhw, bool(align_corners), bwd_attrs)
        return [_torch_to_np(out.to(_np_to_torch(arr).dtype), str(arr.dtype))]

    class ThirdPartyImpl:
        """cross_check 独立参考：einsum 逐步收缩路径（与 golden 的 index_put_ 路径独立）。

        坐标/权重使用相同的 fp32 模型（声明语义基准），代码组织与累加路径独立。
        device 为框架保留参数（XPU 执行器注入）。
        """

        def __init__(
            self,
            *,
            align_corners=False,
            scale_d=0.0,
            scale_h=0.0,
            scale_w=0.0,
            device=None,
            **kwargs,
        ):
            self.align_corners = bool(align_corners)
            self.device = device or "cpu"

        def __call__(self, grad_output, output_size=None, input_size=None, **kwargs):
            g = (
                grad_output
                if torch.is_tensor(grad_output)
                else _np_to_torch(grad_output)
            )
            g = g.detach().to(self.device).to(torch.float32)
            # 非有限输入净化（§4.6 原则）：aten 落点分类为其自身舍入路径（无 snap），
            # 不同后端（XPU CUDA opmath/FMA vs x86）在个别整数落点分歧，b 的
            # INF/NaN 落位随之偏移——b 在 t/g 有限位产生非有限值会扩大对比器
            # special 掩码、退化位精确比较（实测 XPU 端 009/020 FAIL）。第三方仅
            # 承担有限值旁证；NaN/±INF 模式权威在 t vs g（mix_tolerance 已验证
            # 逐位一致）；非有限源的零权重贡献本即为 0，有效落位由 t/g 模式覆盖。
            g = torch.where(torch.isfinite(g), g, torch.zeros_like(g))
            dst_dhw = tuple(int(v) for v in list(input_size)[2:5])
            src_dhw = tuple(int(v) for v in g.shape[2:])
            _check_tp_attrs(
                (
                    kwargs.get("scale_d", 0.0),
                    kwargs.get("scale_h", 0.0),
                    kwargs.get("scale_w", 0.0),
                ),
                src_dhw,
                dst_dhw,
            )
            # 竞品模型：torch aten API（理由见 _third_party_aten）
            out = _third_party_aten(g, dst_dhw, self.align_corners)
            orig = (
                grad_output.dtype
                if torch.is_tensor(grad_output)
                else _np_to_torch(np.asarray(grad_output)).dtype
            )
            return [out.to(orig)]

    third_party = {"torch": ThirdPartyImpl}

    # mix_tolerance（生态算子开源精度标准）：NaN/INF 模式由 fp32 坐标模型保证逐位一致，
    # 有限值误差（golden fp64 累加 vs kernel fp32 累加 ~1e-7）在 rtol/atol 内
    tolerance = {
        "float32": {"standard": "mix_tolerance"},
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
    }


class AclnnUpsampleTrilinear3dBackwardTestSpec:
    """aclnnUpsampleTrilinear3dBackward(gradOut, outputSize, inputSize, alignCorners,
    scalesD, scalesH, scalesW, gradInput)。

    参数跟随 aclnnUpsampleTrilinear3dBackwardGetWorkspaceSize（不含 workspaceSize/executor）。
    scalesD/H/W 为前向 scale（gradOut/gradInput），<=0 表示未设置。
    """

    def golden(
        gradOut,
        outputSize=None,
        inputSize=None,
        alignCorners=False,
        scalesD=0.0,
        scalesH=0.0,
        scalesW=0.0,
        gradInput=None,
        **kwargs,
    ):
        g = (
            gradOut.detach().cpu()
            if torch.is_tensor(gradOut)
            else _np_to_torch(gradOut)
        )
        orig_dtype = g.dtype
        g = g.to(torch.float64)
        src_dhw = tuple(int(v) for v in g.shape[2:])
        dst_dhw = tuple(int(v) for v in list(inputSize)[2:5])
        if outputSize is not None:
            osz = [int(v) for v in np.asarray(outputSize).reshape(-1)]
            if osz and tuple(osz) != src_dhw:
                raise ValueError(
                    f"outputSize {osz} disagrees with gradOut spatial shape {src_dhw}"
                )
        bwd_attrs = _attrs_to_bwd_f32(
            (scalesD, scalesH, scalesW), src_dhw, dst_dhw, bool(alignCorners)
        )
        out = _scatter_backward(g, dst_dhw, bool(alignCorners), bwd_attrs)
        return [out.to(orig_dtype)]

    class ThirdPartyImpl(UpsampleTrilinear3dBackwardTestSpec.ThirdPartyImpl):
        """cross_check 独立参考（aclnn 签名）：torch aten API 竞品模型，
        scale 约定为前向 scale（须为精确尺寸比，见 _check_tp_attrs）。"""

        def __init__(self, *, alignCorners=False, device=None, **kwargs):
            super().__init__(align_corners=alignCorners, device=device)

        def __call__(
            self,
            gradOut,
            outputSize=None,
            inputSize=None,
            scalesD=0.0,
            scalesH=0.0,
            scalesW=0.0,
            gradInput=None,
            **kwargs,
        ):
            g = gradOut if torch.is_tensor(gradOut) else _np_to_torch(gradOut)
            g = g.detach().to(self.device).to(torch.float32)
            # 非有限输入净化（理由见基类 ThirdPartyImpl：aten 落点分类随后端分歧）。
            g = torch.where(torch.isfinite(g), g, torch.zeros_like(g))
            dst_dhw = tuple(int(v) for v in list(inputSize)[2:5])
            src_dhw = tuple(int(v) for v in g.shape[2:])
            _check_tp_attrs((scalesD, scalesH, scalesW), src_dhw, dst_dhw)
            # 竞品模型：torch aten API（理由见 _third_party_aten）
            out = _third_party_aten(g, dst_dhw, self.align_corners)
            orig = (
                gradOut.dtype
                if torch.is_tensor(gradOut)
                else _np_to_torch(np.asarray(gradOut)).dtype
            )
            return [out.to(orig)]

    third_party = {"torch": ThirdPartyImpl}

    # cross_check L0 档（用户决策）：整套判据按 L0 档阈值（mare=10.0 等，L1 档为
    # 5.0）。实测 mare 尾部分布 {5.25~9.82}（跨运行数据有随机性），对 10.0 余量
    # 1.8%——若偶发 >10，回到 06_review_report §4.10 的双侧方案（DS kernel +
    # golden 精确乘积，实测可归零）。
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L0"},
        "float16": {"standard": "cross_check", "level": "L0"},
        "bfloat16": {"standard": "cross_check", "level": "L0"},
    }
