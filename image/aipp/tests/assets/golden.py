#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""aipp 算子测试规范（ttk TestSpec）

提供 aipp 算子的 CPU 真值计算；测试框架按约定传入 images 与 AIPP 配置。
"""

import numpy as np

__spec__ = {"aipp": "AippTestSpec"}


def _read_aipp_cfg(value):
    """读取 aipp 配置文本。

    支持两种写法（与 aipp_tiling.cpp 的判定一致）：
      - 内联：值以 { 开头、} 结尾，内容为 key:value 逗号或换行分隔
      - 文件：值为 cfg 文件路径或文件名
    """
    v = str(value or "").strip()
    if v.startswith("{") and v.endswith("}"):
        return v[1:-1].replace(",", "\n")
    p = _resolve_aipp_config(v)
    with open(p, "r") as f:
        return f.read()


def _resolve_aipp_config(path):
    """把 aipp_config 解析成真实文件路径。

    支持三种写法：
      - 绝对路径：直接用
      - 纯文件名（如 csc_rgb_pad_1.cfg）：从本文件同级的 aipp_config/ 目录找
      - 相对路径：先按 CWD，再按本文件同级目录
    """
    import os

    if not path:
        return path
    if os.path.isabs(path) and os.path.exists(path):
        return path
    base = os.path.dirname(os.path.abspath(__file__))
    cands = [
        os.path.join(base, "aipp_config", path),
        os.path.join(base, path),
        os.path.abspath(path),
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    return path


def _np(x):
    """把 torch 张量 / numpy 数组统一成 numpy（向量化函数入口用）"""
    if x is None:
        return None
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def is_to_gray(image_format, config_dict):
    matrix_r0c0 = float(config_dict.get("matrix_r0c0", 298))  # noqa: F841 保留原实现，未参与灰度判定
    matrix_r0c1 = float(config_dict.get("matrix_r0c1", 516))
    matrix_r0c2 = float(config_dict.get("matrix_r0c2", 0))
    matrix_r1c0 = float(config_dict.get("matrix_r1c0", 298))
    matrix_r1c1 = float(config_dict.get("matrix_r1c1", -100))
    matrix_r1c2 = float(config_dict.get("matrix_r1c2", -208))
    matrix_r2c0 = float(config_dict.get("matrix_r2c0", 298))
    matrix_r2c1 = float(config_dict.get("matrix_r2c1", 0))
    matrix_r2c2 = float(config_dict.get("matrix_r2c2", 409))
    input_bias_0 = float(config_dict.get("input_bias_0", 16))
    input_bias_1 = float(config_dict.get("input_bias_1", 128))
    input_bias_2 = float(config_dict.get("input_bias_2", 128))
    output_bias_0 = float(config_dict.get("output_bias_0", 16))
    output_bias_1 = float(config_dict.get("output_bias_1", 128))
    output_bias_2 = float(config_dict.get("output_bias_2", 128))

    if (
        matrix_r1c0 == 0
        and matrix_r1c1 == 0
        and matrix_r1c2 == 0
        and matrix_r2c0 == 0
        and matrix_r2c1 == 0
        and matrix_r2c2 == 0
    ):
        if (
            image_format == "YUV420SP_U8"
            and input_bias_0 == 0
            and input_bias_1 == 0
            and input_bias_2 == 0
            and matrix_r0c1 == 0
            and matrix_r0c2 == 0
        ):
            return True
        elif (
            image_format == "RGB888_U8"
            and output_bias_0 == 0
            and output_bias_1 == 0
            and output_bias_2 == 0
        ):
            return True
        elif (
            image_format == "XRGB8888_U8"
            and output_bias_0 == 0
            and output_bias_1 == 0
            and output_bias_2 == 0
        ):
            return True

    return False


def yuv420sp_to_gray_batch(
    u8_yuv420sp_batch, output_size_h, output_size_w, config_dict
):
    import torch

    batch_num = u8_yuv420sp_batch.shape[0]
    rgb_batch = np.zeros((batch_num, output_size_h, output_size_w, 3), dtype=np.uint8)
    matrix_r0c0 = float(config_dict.get("matrix_r0c0", 256))
    for batch_index in range(batch_num):
        image = u8_yuv420sp_batch[batch_index]
        ytmp = np.round((image[:, :, 0] * matrix_r0c0 * 2 + 1) / 512)
        rgb_batch[batch_index, :, :, 0] = np.clip(ytmp, 0, 255)
        rgb_batch[batch_index, :, :, 1] = 0
        rgb_batch[batch_index, :, :, 2] = 0

    return torch.from_numpy(rgb_batch)


def yuv420sp_to_rgb888_batch(
    u8_yuv420sp_batch, u8_yuv420sp_uvbatch, output_size_h, output_size_w, config_dict
):
    """YUV420SP -> RGB888（向量化，与循环版逐位一致；兼容 torch/numpy 入参）"""
    import torch

    img = _np(u8_yuv420sp_batch)
    uvb = _np(u8_yuv420sp_uvbatch)
    swap = config_dict.get("rbuv_swap_switch", "false")
    m = [
        float(config_dict.get(k, d))
        for k, d in (
            ("matrix_r0c0", 298),
            ("matrix_r0c1", 516),
            ("matrix_r0c2", 0),
            ("matrix_r1c0", 298),
            ("matrix_r1c1", -100),
            ("matrix_r1c2", -208),
            ("matrix_r2c0", 298),
            ("matrix_r2c1", 0),
            ("matrix_r2c2", 409),
        )
    ]
    ib = [
        float(config_dict.get(k, d))
        for k, d in (("input_bias_0", 16), ("input_bias_1", 128), ("input_bias_2", 128))
    ]

    B = img.shape[0]
    y = img[:, :output_size_h, :output_size_w, 0].astype(np.float64)
    H2 = uvb.shape[1]
    W2 = uvb.shape[2] // 2
    uv = uvb[:, :H2, : W2 * 2, 0].reshape(B, H2, W2, 2).astype(np.float64)
    u, v = uv[:, :, :, 0], uv[:, :, :, 1]
    if swap == "true":
        u, v = v, u

    def _up(a):
        idx_h = np.minimum(np.arange(output_size_h) // 2, a.shape[1] - 1)
        idx_w = np.minimum(np.arange(output_size_w) // 2, a.shape[2] - 1)
        return a[:, idx_h][:, :, idx_w]

    rt = y - ib[0]
    gt = _up(u) - ib[1]
    bt = _up(v) - ib[2]
    out = np.zeros((B, output_size_h, output_size_w, 3), dtype=np.float32)
    for c, (a, b, cc) in enumerate(
        ((m[0], m[1], m[2]), (m[3], m[4], m[5]), (m[6], m[7], m[8]))
    ):
        val = np.round((a * rt * 2 + b * gt * 2 + cc * bt * 2 + 1) / 512)
        out[:, :, :, c] = np.clip(val, 0, 255)
    return torch.from_numpy(out)


def rgb888_to_yuv420sp_batch(u8_rgb_batch, output_size_h, output_size_w, config_dict):
    """RGB888 -> YUV444 排布（向量化，兼容 torch/numpy 入参）"""
    import torch

    rgb_in = _np(u8_rgb_batch)
    swap = config_dict.get("rbuv_swap_switch", "false")
    m = [
        float(config_dict.get(k, d))
        for k, d in (
            ("matrix_r0c0", 298),
            ("matrix_r0c1", 516),
            ("matrix_r0c2", 0),
            ("matrix_r1c0", 298),
            ("matrix_r1c1", -100),
            ("matrix_r1c2", -208),
            ("matrix_r2c0", 298),
            ("matrix_r2c1", 0),
            ("matrix_r2c2", 409),
        )
    ]
    ob = [
        float(config_dict.get(k, d))
        for k, d in (
            ("output_bias_0", 16),
            ("output_bias_1", 128),
            ("output_bias_2", 128),
        )
    ]

    rgb = rgb_in[:, :output_size_h, :output_size_w, :3].astype(np.float64)
    r, g, b = rgb[:, :, :, 0], rgb[:, :, :, 1], rgb[:, :, :, 2]
    if swap == "true":
        r, b = b, r
    out = np.zeros((rgb_in.shape[0], output_size_h, output_size_w, 3), dtype=np.float32)
    for c, (a, bb, cc) in enumerate(
        ((m[0], m[1], m[2]), (m[3], m[4], m[5]), (m[6], m[7], m[8]))
    ):
        val = np.round((a * r * 2 + bb * g * 2 + cc * b * 2 + 1) / 512) + ob[c]
        out[:, :, :, c] = np.clip(val, 0, 255)
    return torch.from_numpy(out)


def rgb888_to_gray_batch(u8_rgb_batch, output_size_h, output_size_w, config_dict):
    """RGB888 -> Gray（向量化，兼容 torch/numpy 入参）"""
    import torch

    rgb_in = _np(u8_rgb_batch)
    swap = config_dict.get("rbuv_swap_switch", "false")
    m0 = float(config_dict.get("matrix_r0c0", 298))
    m1 = float(config_dict.get("matrix_r0c1", 516))
    m2 = float(config_dict.get("matrix_r0c2", 0))

    rgb = rgb_in[:, :output_size_h, :output_size_w, :3].astype(np.float64)
    r, g, b = rgb[:, :, :, 0], rgb[:, :, :, 1], rgb[:, :, :, 2]
    if swap == "true":
        r, b = b, r
    y = np.round((m0 * r * 2 + m1 * g * 2 + m2 * b * 2 + 1) / 512)
    out = np.zeros((rgb_in.shape[0], output_size_h, output_size_w, 3), dtype=np.uint8)
    out[:, :, :, 0] = np.clip(y, 0, 255)
    return torch.from_numpy(out)


def yuv420sp_to_yuv444_batch(
    u8_yuv420sp_batch, u8_yuv420sp_uvbatch, output_size_h, output_size_w, config_dict
):
    """YUV420SP -> YUV444（向量化，兼容 torch/numpy 入参）"""
    import torch

    img = _np(u8_yuv420sp_batch)
    uvb = _np(u8_yuv420sp_uvbatch)
    swap = config_dict.get("rbuv_swap_switch", "false")
    B = img.shape[0]
    y = img[:, :output_size_h, :output_size_w, 0]
    H2 = uvb.shape[1]
    W2 = uvb.shape[2] // 2
    uv = uvb[:, :H2, : W2 * 2, 0].reshape(B, H2, W2, 2)
    u, v = uv[:, :, :, 0], uv[:, :, :, 1]
    if swap == "true":
        u, v = v, u

    def _up(a):
        idx_h = np.minimum(np.arange(output_size_h) // 2, a.shape[1] - 1)
        idx_w = np.minimum(np.arange(output_size_w) // 2, a.shape[2] - 1)
        return a[:, idx_h][:, :, idx_w]

    out = np.zeros((B, output_size_h, output_size_w, 3), dtype=np.float32)
    out[:, :, :, 0] = y
    out[:, :, :, 1] = _up(u)
    out[:, :, :, 2] = _up(v)
    return torch.from_numpy(out)


def xrgb8888_to_rgb888_batch(u8_xrgb_batch, config_dict):
    rbuv_swap_switch = config_dict.get("rbuv_swap_switch", "false")
    ax_swap_switch = config_dict.get("ax_swap_switch", "false")

    if ax_swap_switch == "true":
        rgb_batch = u8_xrgb_batch[:, :, :, 1:4]
    else:
        rgb_batch = u8_xrgb_batch[:, :, :, 0:3]

    if rbuv_swap_switch == "true":
        # 交换R和B通道
        bgr_batch = rgb_batch[:, :, :, [2, 1, 0]]
        return bgr_batch
    else:
        return rgb_batch


def _aipp_output(images, aipp_config_path, input_format, output_format, output_dtype):
    import torch

    input_format = input_format
    output_format = output_format
    output_dtypes = output_dtype

    config = _read_aipp_cfg(aipp_config_path)
    config_lines = config.split("\n")
    config_dict = {}
    for line in config_lines:
        if ":" in line:
            key, value = line.strip().split(":")
            config_dict[key.strip()] = value.strip()

    image_format = config_dict.get("input_format", "")
    csc_switch = config_dict.get("csc_switch", "false")
    crop_switch = config_dict.get("crop", "false")
    padding_switch = config_dict.get("padding", "false")

    mean_chn = [
        float(config_dict.get("mean_chn_0", 0)),
        float(config_dict.get("mean_chn_1", 0)),
        float(config_dict.get("mean_chn_2", 0)),
        float(config_dict.get("mean_chn_3", 0)),
    ]
    min_chn = [
        float(config_dict.get("min_chn_0", 0)),
        float(config_dict.get("min_chn_1", 0)),
        float(config_dict.get("min_chn_2", 0)),
        float(config_dict.get("min_chn_3", 0)),
    ]
    var_reci_chn = [
        float(config_dict.get("var_reci_chn_0", 1)),
        float(config_dict.get("var_reci_chn_1", 1)),
        float(config_dict.get("var_reci_chn_2", 1)),
        float(config_dict.get("var_reci_chn_3", 1)),
    ]

    input_tensor = images
    input_size_h = input_tensor.shape[1]
    input_size_w = input_tensor.shape[2]

    src_image_size_w = int(config_dict.get("src_image_size_w", input_size_w))
    src_image_size_h = int(config_dict.get("src_image_size_h", input_size_h))
    start_offset_h = int(config_dict.get("load_start_pos_h", 0))
    start_offset_w = int(config_dict.get("load_start_pos_w", 0))
    output_size_h = int(config_dict.get("crop_size_h", input_size_h))
    output_size_w = int(config_dict.get("crop_size_w", input_size_w))

    left_pad = (
        int(config_dict.get("left_padding_size", 0)) if padding_switch == "true" else 0
    )
    right_pad = (
        int(config_dict.get("right_padding_size", 0)) if padding_switch == "true" else 0
    )
    top_pad = (
        int(config_dict.get("top_padding_size", 0)) if padding_switch == "true" else 0
    )
    bottom_pad = (
        int(config_dict.get("bottom_padding_size", 0))
        if padding_switch == "true"
        else 0
    )
    pad_value = (
        float(config_dict.get("padding_value", 0)) if padding_switch == "true" else 0
    )

    padding_size = [left_pad, right_pad, top_pad, bottom_pad]

    if crop_switch == "false":
        start_offset_h = 0
        start_offset_w = 0
        output_size_h = src_image_size_h
        output_size_w = src_image_size_w

    if isinstance(input_tensor, np.ndarray):
        input_tensor = torch.from_numpy(input_tensor)
    if input_tensor.dtype != torch.uint8:
        input_tensor = input_tensor.byte()

    # CROP
    cropped = input_tensor[
        :,
        start_offset_h : start_offset_h + output_size_h,
        start_offset_w : start_offset_w + output_size_w,
        :,
    ]
    cropped_float32 = cropped.float()

    to_gray = is_to_gray(image_format, config_dict)
    # CSC
    if image_format == "YUV420SP_U8" and csc_switch == "false":
        uv_h_s = src_image_size_h + start_offset_h // 2
        uv_h_e = src_image_size_h + (start_offset_h + output_size_h + 1) // 2
        uv_w = min(
            ((output_size_w + 1) // 2) * 2, input_tensor.shape[2] - start_offset_w
        )
        cropped_uv = input_tensor[
            :, uv_h_s:uv_h_e, start_offset_w : start_offset_w + uv_w, :
        ]
        cropped_uv_float32 = cropped_uv.float()
        cropped_yuv444_batch = yuv420sp_to_yuv444_batch(
            cropped_float32,
            cropped_uv_float32,
            output_size_h,
            output_size_w,
            config_dict,
        )
        cropped_float32 = cropped_yuv444_batch.float()
    elif image_format == "YUV420SP_U8" and csc_switch == "true":
        uv_h_s = src_image_size_h + start_offset_h // 2
        uv_h_e = src_image_size_h + (start_offset_h + output_size_h + 1) // 2
        uv_w = min(
            ((output_size_w + 1) // 2) * 2, input_tensor.shape[2] - start_offset_w
        )
        cropped_uv = input_tensor[
            :, uv_h_s:uv_h_e, start_offset_w : start_offset_w + uv_w, :
        ]
        cropped_uv_float32 = cropped_uv.float()
        if to_gray:
            cropped_rgb_batch = yuv420sp_to_gray_batch(
                cropped_float32, output_size_h, output_size_w, config_dict
            )
        else:
            cropped_rgb_batch = yuv420sp_to_rgb888_batch(
                cropped_float32,
                cropped_uv_float32,
                output_size_h,
                output_size_w,
                config_dict,
            )
        cropped_float32 = cropped_rgb_batch.float()
    elif image_format == "RGB888_U8" and csc_switch == "true":
        if to_gray:
            cropped_rgb_batch = rgb888_to_gray_batch(
                cropped_float32, output_size_h, output_size_w, config_dict
            )
            cropped_float32 = cropped_rgb_batch.float()
        else:
            cropped_yuv_batch = rgb888_to_yuv420sp_batch(
                cropped_float32, output_size_h, output_size_w, config_dict
            )
            cropped_float32 = cropped_yuv_batch.float()
    elif image_format == "RGB888_U8" and csc_switch == "false":
        rbuv_swap_switch = config_dict.get("rbuv_swap_switch", "false")
        if rbuv_swap_switch == "true":
            cropped_float32 = cropped_float32[:, :, :, [2, 1, 0]]
    elif image_format == "YUV400_U8" and csc_switch == "false":
        y_channel = cropped_float32[:, :, :, 0:1]
        zero_channel = torch.zeros_like(y_channel)
        cropped_float32 = torch.cat([y_channel, zero_channel, zero_channel], dim=3)
    elif image_format == "XRGB8888_U8" and csc_switch == "false":
        cropped_rgb_batch = xrgb8888_to_rgb888_batch(cropped_float32, config_dict)
        cropped_float32 = cropped_rgb_batch.float()
    elif image_format == "XRGB8888_U8" and csc_switch == "true":
        # 只提取RGB通道，不做rbuv_swap，由后续CSC函数统一处理
        ax_swap_switch = config_dict.get("ax_swap_switch", "false")
        if ax_swap_switch == "true":
            cropped_rgb_float32 = cropped_float32[:, :, :, 1:4]
        else:
            cropped_rgb_float32 = cropped_float32[:, :, :, 0:3]
        if to_gray:
            cropped_gray_batch = rgb888_to_gray_batch(
                cropped_rgb_float32, output_size_h, output_size_w, config_dict
            )
            cropped_float32 = cropped_gray_batch.float()
        else:
            cropped_yuv_batch = rgb888_to_yuv420sp_batch(
                cropped_rgb_float32, output_size_h, output_size_w, config_dict
            )
            cropped_float32 = cropped_yuv_batch.float()

    # DTC
    channel_num = cropped_float32.size(3)
    dtc_float32 = cropped_float32.clone()
    if output_dtypes != "uint8":
        for c in range(channel_num):
            temp = (cropped_float32[:, :, :, c] - mean_chn[c]).to(torch.float16)
            min_chn_half = torch.tensor(min_chn[c], dtype=torch.float16)
            var_reci_chn_half = torch.tensor(var_reci_chn[c], dtype=torch.float16)
            dtc_float32[:, :, :, c] = (temp - min_chn_half) * var_reci_chn_half

    if padding_switch == "true":
        dtc_float32 = torch.nn.functional.pad(
            dtc_float32,
            (0, 0, padding_size[0], padding_size[1], padding_size[2], padding_size[3]),
            value=pad_value,
        )

    # 输出是 NCHW transpose
    if output_format == "NCHW":
        dtc_float32 = dtc_float32.permute(0, 3, 1, 2)

    if output_dtypes == "uint8":
        golden = dtc_float32.byte()
    else:
        # 转换为float16
        golden = dtc_float32.half()

    golden = golden.numpy()

    return golden


class AippTestSpec:
    """aipp kernel 通路测试规范。

    golden 直接基于传入的 images 计算；格式信息由框架以关键字参数传入
    （output_formats / output_dtypes / input_formats 等）。
    """

    @staticmethod
    def _first(v, default=""):
        """('NCHW') / ('NCHW',) / ('NHWC', None) / 'NCHW' -> 'NCHW'"""
        if v is None:
            return default
        if isinstance(v, str):
            return v
        try:
            for x in v:
                if x:
                    return str(x)
        except TypeError:
            pass
        return default

    @staticmethod
    def golden(
        images,
        params,
        *,
        aipp_config_path=None,
        input_formats=None,
        output_formats=None,
        output_dtypes=None,
        **kwargs,
    ):
        outf = AippTestSpec._first(output_formats, "NCHW")
        outd = AippTestSpec._first(output_dtypes, "float16")
        inf = AippTestSpec._first(input_formats, "")
        y = _aipp_output(images, aipp_config_path, inf, outf, outd)
        return [y]

    tolerance = {
        "float16": {"standard": "isclose", "rtol": 0.001, "ptol": 0.001},
        "float32": {"standard": "isclose", "rtol": 0.0001, "ptol": 0.0001},
        "uint8": {"standard": "binary_equal"},
        "int8": {"standard": "binary_equal"},
    }
