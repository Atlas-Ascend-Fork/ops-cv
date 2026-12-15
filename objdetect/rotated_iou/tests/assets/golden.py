#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""Independent rotated-box IoU/IoF reference for RotatedIou (TTK kernel/GEIR path)."""

import numpy as np

__spec__ = {"rotated_iou": "RotatedIouKernelSpec"}


def _decode(one):
    """[5] fields -> center, half sizes, sin/cos (float64)."""
    if one[4] != one[4]:
        raise ValueError("non-finite input")
    if _decode.trans:
        cx = (float(one[0]) + float(one[2])) / 2.0
        cy = (float(one[1]) + float(one[3])) / 2.0
        hw = abs(float(one[2]) - float(one[0])) / 2.0
        hh = abs(float(one[3]) - float(one[1])) / 2.0
        theta = float(one[4])
    else:
        cx, cy = float(one[0]), float(one[1])
        hw, hh = float(one[2]) / 2.0, float(one[3]) / 2.0
        theta = float(one[4])
    t = theta * 0.01745329252
    return cx, cy, hw, hh, np.sin(t), np.cos(t)


def _corners(d):
    cx, cy, hw, hh, sn, cs = _decode(d)
    out = []
    for u, v in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)):
        out.append((cx + u * cs - v * sn, cy + u * sn + v * cs))
    return out


def _clip_area(a, q):
    """Inclusive Sutherland-Hodgman intersection area of two convex quads."""
    pa = _corners(a)
    pq = _corners(q)
    poly = [p for p in pa]
    for k in range(4):
        v0 = pq[k]
        e = (pq[(k + 1) % 4][0] - v0[0], pq[(k + 1) % 4][1] - v0[1])
        nxt = []
        count = len(poly)
        for idx in range(count):
            p = poly[idx]
            prev = poly[(idx - 1) % count]
            # CCW clip quad: inside when the cross product is non-negative.
            ds = e[0] * (prev[1] - v0[1]) - e[1] * (prev[0] - v0[0])
            de = e[0] * (p[1] - v0[1]) - e[1] * (p[0] - v0[0])
            keep_p = de >= 0.0
            keep_prev = ds >= 0.0
            if keep_p != keep_prev:
                denom = ds - de
                t = ds / denom if denom != 0.0 else 0.0
                nxt.append(
                    (prev[0] + t * (p[0] - prev[0]), prev[1] + t * (p[1] - prev[1]))
                )
            if keep_p:
                nxt.append(p)
        poly = nxt
        if len(poly) < 3:
            return 0.0
    area = 0.0
    for idx in range(len(poly)):
        p = poly[idx]
        qn = poly[(idx + 1) % len(poly)]
        area += p[0] * qn[1] - p[1] * qn[0]
    return abs(area) / 2.0


class RotatedIouKernelSpec:
    """RotatedIou kernel/GEIR test specification."""

    tolerance = {
        "float32": {"standard": "mix_tolerance"},
    }

    @staticmethod
    def golden(
        boxes,
        query_boxes,
        trans=False,
        mode="iof",
        is_cross=False,
        v_threshold=0.0,
        e_threshold=0.0,
        **kwargs,
    ):
        """Compute [B, N, K] or [B, N, 1] from the actual device inputs."""
        _decode.trans = bool(trans)
        b = np.asarray(boxes, dtype=np.float32)
        q = np.asarray(query_boxes, dtype=np.float32)
        bdim, _, n = b.shape
        k = q.shape[2]
        out = np.zeros((bdim, n, k if is_cross else 1), dtype=np.float32)

        for bi in range(bdim):
            for ni in range(n):
                kk = range(k) if is_cross else [0]
                for ki in kk:
                    a = b[bi, :, ni]
                    qv = q[bi, :, ki]
                    aq = qv if is_cross else q[bi, :, ni]
                    da = _decode(a)
                    dq = _decode(aq)
                    if da[2] <= 0.0 or da[3] <= 0.0 or dq[2] <= 0.0 or dq[3] <= 0.0:
                        continue
                    area = _clip_area(a, aq)
                    if area <= 0.0:
                        continue
                    area_b = (2.0 * da[2]) * (2.0 * da[3])
                    area_q = (2.0 * dq[2]) * (2.0 * dq[3])
                    if mode == "iou":
                        denom = area_b + area_q - area + 1e-6
                    else:
                        denom = area_b + 1e-6
                    out[bi, ni, ki] = np.float32(area / denom)

        return [out]
