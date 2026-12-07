# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Arch35 partition coverage for concrete, contract-valid GridUnnormal inputs."""

from math import prod
from operator import mod


def total_elements(shape):
    if len(shape) != 4 or shape[-1] != 2 or any(d < 0 for d in shape):
        raise ValueError("expected concrete [batch, height, width, 2] storage shape")
    return prod(shape)


def tile_capacity(dtype, resources):
    _, ub_size = resources
    width = {"float16": 2, "float32": 4}[dtype]
    # Double buffering for grid, assist, diff and the INT32 position tensor.
    bytes_per_element = 2 * (3 * width + 4)
    capacity = ((ub_size - 8192) // (64 * bytes_per_element)) * 64
    if capacity < 64:
        raise ValueError("insufficient UB for one aligned tile")
    return capacity


def ceil_div(numerator, denominator):
    return (numerator + denominator - 1) // denominator


def per_core(total, resources):
    core_num, _ = resources
    if core_num <= 0:
        raise ValueError("AIV core count must be positive")
    return ceil_div(total, core_num)


def used_cores(total, per_core_num, resources):
    core_num, _ = resources
    if total == 0:
        return 1
    return min(core_num, max(1, ceil_div(total, per_core_num)))


def last_core_len(total, per_core_num, used):
    return total - (used - 1) * per_core_num


# Ordered dependencies shared by the native factor solver and CSV coverage checks.
RULES = (
    ("tiling.total", ("grid.shape",), total_elements),
    ("tiling.ub_factor", ("grid.dtype", "platform.resources"), tile_capacity),
    ("tiling.per_core", ("tiling.total", "platform.resources"), per_core),
    (
        "tiling.used_cores",
        ("tiling.total", "tiling.per_core", "platform.resources"),
        used_cores,
    ),
    (
        "tiling.last_core_len",
        ("tiling.total", "tiling.per_core", "tiling.used_cores"),
        last_core_len,
    ),
    ("tiling.max_core_len", ("tiling.total", "tiling.per_core"), min),
    ("tiling.max_core_tiles", ("tiling.max_core_len", "tiling.ub_factor"), ceil_div),
    ("tiling.max_core_remainder", ("tiling.max_core_len", "tiling.ub_factor"), mod),
    ("tiling.last_core_tiles", ("tiling.last_core_len", "tiling.ub_factor"), ceil_div),
    ("tiling.last_core_remainder", ("tiling.last_core_len", "tiling.ub_factor"), mod),
)


def partition(shape, dtype, core_num, ub_size):
    """Derive the host launch and longest/last-core tile counts for a case."""
    factors = {
        "grid.shape": shape,
        "grid.dtype": dtype,
        "platform.resources": (core_num, ub_size),
    }
    for key, sources, rule in RULES:
        factors[key] = rule(*(factors[source] for source in sources))
    return {key.split(".")[1]: factors[key] for key, _, _ in RULES}


# CannbotHarness injects the registration callback when loading a design.
register = globals().get("solves")
if register is not None:
    for target, inputs, function in RULES:
        register(target, sources=list(inputs))(function)


# 约束追溯表（arch35 implementation coverage）
# R9  @solves: UB capacity is the largest aligned tile that fits.
# R10 @solves: Active cores cover the concrete storage shape without gaps.
# R11 @solves: Tile iterations cover the longest and last active core.
# 追溯表结束
def _validate_r9(case):
    """R9: one more 64-element tile group must exceed the usable UB budget."""
    factor = case["tiling.ub_factor"]
    _, ub_bytes = case["platform.resources"]
    bytes_per_element = {"float16": 20, "float32": 32}[case["grid.dtype"]]
    usable = ub_bytes - 8192
    fits = factor * bytes_per_element <= usable < (factor + 64) * bytes_per_element
    return [] if factor >= 64 and factor % 64 == 0 and fits else ["R9_ub_capacity"]


def _validate_r10(case):
    """R10: each active core owns an adjacent interval, with a possibly shorter last one."""
    total = case["tiling.total"]
    cores, _ = case["platform.resources"]
    width = case["tiling.per_core"]
    used = case["tiling.used_cores"]
    last = case["tiling.last_core_len"]
    longest = case["tiling.max_core_len"]
    if total != prod(case["grid.shape"]):
        return ["R10_total"]
    if total == 0:
        return [] if (width, used, last, longest) == (0, 1, 0, 0) else ["R10_empty"]
    if not (width - 1) * cores < total <= width * cores or not 1 <= used <= cores:
        return ["R10_core_partition"]
    if not 1 <= last <= width or (used - 1) * width + last != total or longest != width:
        return ["R10_core_length"]
    return []


def _validate_r11(case):
    """R11: full tiles and a possible final partial tile exactly cover each distinct core length."""
    capacity = case["tiling.ub_factor"]
    for prefix in ("tiling.max_core", "tiling.last_core"):
        length = case[prefix + "_len"]
        tiles = case[prefix + "_tiles"]
        remainder = case[prefix + "_remainder"]
        if not 0 <= remainder < capacity or tiles < int(remainder > 0):
            return ["R11_tile_bounds"]
        if (tiles - int(remainder > 0)) * capacity + remainder != length:
            return ["R11_tile_length"]
    return []


def validate_constraints(case):
    """Check derived tiling metadata when a case carries the arch35 coverage projection."""
    if not any(key.startswith("tiling.") for key in case):
        return []
    if any(key not in case for key, _, _ in RULES):
        return ["incomplete_tiling_metadata"]
    return _validate_r9(case) + _validate_r10(case) + _validate_r11(case)
