# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Validate value ranges for nonempty GridUnnormal functional ST cases.

Add this directory to the ST generator's Python search path. In the assist
range solver, call constrain_assist_range with the grid and assist ranges,
input dtype and align_corners. Validate the chosen ranges independently with
validate_position_range before freezing the design.
"""

import math
import struct
from itertools import product


_FP32 = struct.Struct(">f")
_INPUT_FORMAT = {"float16": struct.Struct(">e"), "float32": _FP32}
_INT32_LIMIT = 2**31
_MAX_SAFE_FP32 = _INT32_LIMIT - 128  # binary32 predecessor of 2**31


class PositionOverflow(ValueError):
    """A declared input combination produces an unsupported position."""


def _round(value, fmt=_FP32):
    try:
        return fmt.unpack(fmt.pack(value))[0]
    except OverflowError:
        return -math.inf if value < 0 else math.inf
    except struct.error as exc:
        raise ValueError(f"expected a numeric value, got {value!r}") from exc


def _limits(values, fmt):
    if not isinstance(values, (tuple, list)) or len(values) < 2:
        raise ValueError("expected [lower, upper, ...optional required values]")
    cast = [_round(x, fmt) for x in values]
    if not all(map(math.isfinite, cast)) or values[0] > values[1]:
        raise ValueError(f"nonfinite or reversed input range: {values!r}")
    return min(cast), max(cast)


def validate_position_range(grid_range, assist_range, dtype, align_corners=False):
    """Return normally if all candidates are in domain; otherwise raise ValueError."""
    if dtype not in _INPUT_FORMAT or not isinstance(align_corners, bool):
        raise ValueError("expected float16 or float32 and a boolean align_corners")
    fmt = _INPUT_FORMAT[dtype]
    # With either operand fixed, the coordinate is monotone in the other.
    for g, a in product(_limits(grid_range, fmt), _limits(assist_range, fmt)):
        t = _round(_round(g + 1.0) * 0.5)
        p = (
            _round(t * _round(a - 1.0))
            if align_corners
            else _round(_round(t * a) - 0.5)
        )
        if not math.isfinite(p) or not -_INT32_LIMIT <= math.floor(p) < _INT32_LIMIT:
            raise PositionOverflow(
                f"grid={g}, assist={a}, align_corners={align_corners}: pos_base={p}"
            )


def constrain_assist_range(grid_range, assist_range, dtype, align_corners=False):
    """Return the safe original or repaired range; raise ValueError to reject the candidate."""
    try:
        validate_position_range(grid_range, assist_range, dtype, align_corners)
        return assist_range
    except PositionOverflow:
        if dtype != "float32" or assist_range[1] != _INT32_LIMIT - 1:
            raise

    # Only the range endpoint is adjustable. Keep its lower bound and any
    # explicitly required values intact, and reject if they prevent the repair.
    candidate = list(assist_range)
    candidate[1] = _MAX_SAFE_FP32
    if isinstance(assist_range, tuple):
        candidate = tuple(candidate)
    validate_position_range(grid_range, candidate, dtype, align_corners)
    return candidate
