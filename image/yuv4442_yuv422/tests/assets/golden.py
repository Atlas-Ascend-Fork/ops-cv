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

import torch


__golden__ = {"kernel": {"yuv4442_yuv422": "yuv4442_yuv422_golden"}}


def yuv4442_yuv422_golden(x, **kwargs):
    """Convert (H, W, 4) YUV444 to (H, W, 2) YUV422 with ties rounded to even."""
    h, w, channels = x.shape
    if channels != 4:
        raise ValueError(f"Input channels must be 4, got {channels}")

    # Chroma alternates across the whole image, so odd-width rows start with alternating U and V.
    pixels = torch.from_numpy(x).reshape(-1, 4)
    y = torch.empty((h * w, 2), dtype=torch.float32)
    y[:, 0] = pixels[:, 0]
    y[0::2, 1] = pixels[0::2, 1]
    y[1::2, 1] = pixels[1::2, 2]
    return y.round_().clamp_(0, 255).to(torch.uint8).reshape(h, w, 2).numpy()
