# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Deterministic regression and performance inputs, independent of the kernel."""

import numpy as np


def byte_domain():
    for w in [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129]:
        for phase in [0, 1]:
            a = np.zeros((513, w), np.uint8)
            for val in range(256):
                a[2 * val, (val + phase) % w] = val
            yield f"all-bytes-{phase}-513x{w}", a
        for seed in [0, 1]:
            rng = np.random.default_rng(9160 + seed)
            a = rng.integers(0, 256, (65, w), dtype=np.uint8)
            a[rng.random(a.shape) < 0.5] = 0
            yield f"byte-tail-{seed}-65x{w}", a


def dispatch():
    rng = np.random.default_rng(2026112801)
    for h, w in [
        (511, 513),
        (512, 512),
        (513, 513),
        (64, 4096),
        (65, 4096),
        (129, 2049),
        (1024, 1023),
        (1024, 1024),
        (1025, 1025),
        (4096, 65),
        (2049, 129),
        (288, 1024),
        (289, 1024),
    ]:
        for pattern in [
            "zero",
            "full",
            "checker",
            "islands",
            "snake",
            "random10",
            "random30",
            "random50",
            "random70",
            "random90",
            "middle-band",
            "sample-rows-zero",
        ]:
            a = np.zeros((h, w), np.uint8)
            if pattern == "full":
                a.fill(255)
            elif pattern == "checker":
                a[:] = (np.indices((h, w)).sum(axis=0) % 2).astype(np.uint8)
            elif pattern == "islands":
                a[::2, ::2] = 129
            elif pattern == "snake":
                a[::2] = 1
                for y in range(1, h, 2):
                    a[y, -1 if y % 4 == 1 else 0] = 255
            elif pattern.startswith("random"):
                a[:] = (rng.random((h, w)) < int(pattern[6:]) / 100).astype(
                    np.uint8
                ) * 37
            elif pattern == "middle-band":
                a[h // 3 : 2 * h // 3] = 255
            elif pattern == "sample-rows-zero":
                a[:] = (rng.random((h, w)) < 0.5).astype(np.uint8) * 255
                for cores in [4, 8, 16, 32, 40]:
                    for scale in [1, 2]:
                        rows = (h + scale - 1) // scale
                        for core in range(min(rows, cores)):
                            y = rows * core // min(rows, cores) * scale
                            a[max(0, y - 1) : min(h, y + 3)] = 0
            yield f"dispatch-{pattern}-{h}x{w}", a


def uniform():
    for h, w in [(1025, 1025), (1081, 1919), (2049, 513)]:
        for pattern in [
            "zero",
            "full",
            "nonzero-values",
            "one-hole",
            "one-pixel",
            "middle-band",
            "snake",
        ]:
            a = np.zeros((h, w), np.uint8)
            if pattern in ["full", "one-hole"]:
                a.fill(255)
            if pattern == "nonzero-values":
                a[:] = (
                    np.arange(h * w, dtype=np.uint32).reshape(h, w) % 255 + 1
                ).astype(np.uint8)
            if pattern == "one-hole":
                a[h // 2, w // 2] = 0
            if pattern == "one-pixel":
                a[h // 2, w // 2] = 128
            if pattern == "middle-band":
                a[h // 3 : 2 * h // 3, 1:-1] = 129
            if pattern == "snake":
                a[::2, :] = 1
                for y in range(1, h, 2):
                    a[y, -1 if y % 4 == 1 else 0] = 255
            yield f"uniform-{pattern}-{h}x{w}", a


def density():
    rng = np.random.default_rng(2026112716)
    for h, w in [(512, 512), (2160, 3840)]:
        for density in [2, 10, 20, 30, 40, 50, 60, 75, 90]:
            a = (rng.random((h, w)) < density / 100).astype(np.uint8) * 37
            yield f"density{density}-{h}x{w}", a
        random = (rng.random((h, w)) < 0.5).astype(np.uint8) * 255
        for name in ["top_half", "left_half", "quarters", "sample_rows_zero"]:
            a = random.copy()
            if name == "top_half":
                a[h // 2 :] = 0
            elif name == "left_half":
                a[:, w // 2 :] = 255
            elif name == "quarters":
                a[: h // 2, : w // 2] = 0
                a[h // 2 :, w // 2 :] = 255
            else:
                # Deliberately unrepresentative sampled rows; semantics must remain exact.
                for c in range(40):
                    for scale in [1, 2]:
                        y = ((h + scale - 1) // scale) * c // 40 * scale
                        a[max(0, y - 1) : min(h, y + 3)] = 0
            yield f"heterogeneous-{name}-{h}x{w}", a


def geometry():
    rng = np.random.default_rng(2026112803)
    for h, w in [
        (64, 4096),
        (65, 4096),
        (129, 2049),
        (257, 1025),
        (288, 1024),
        (289, 1024),
        (513, 513),
        (1025, 257),
        (2049, 129),
        (4096, 65),
        (4096, 64),
        (1024, 1024),
    ]:
        for kind in ["random10", "random50", "half50"]:
            a = (rng.random((h, w)) < (0.1 if kind == "random10" else 0.5)).astype(
                np.uint8
            ) * 173
            if kind == "half50":
                a[h // 2 :] = 0
            yield f"geometry-{kind}-{h}x{w}", a


def threshold():
    rng = np.random.default_rng(2026112715)
    for h, w in [
        (63, 65),
        (64, 64),
        (65, 67),
        (127, 129),
        (128, 128),
        (129, 129),
        (255, 257),
        (256, 256),
        (257, 257),
    ]:
        y, x = np.indices((h, w))
        patterns = {
            "zero": np.zeros((h, w), np.uint8),
            "checker": ((x + y) % 2 * 7).astype(np.uint8),
            "islands": (((x % 2 == 0) & (y % 2 == 0)) * 19).astype(np.uint8),
            "grid3": (((x % 3 == 0) & (y % 3 == 0)) * 255).astype(np.uint8),
            "sparse": (rng.random((h, w)) < 0.001).astype(np.uint8) * 33,
        }
        for name, image in patterns.items():
            yield f"threshold-{name}-{h}x{w}", image
        edge = min(63, w - 2)
        single = min(64, w - 1)
        for first, second in [
            ((h // 2, edge), (h // 2, edge + 1)),
            ((h // 2, single), (h // 2, single)),
        ]:
            a = np.zeros((h, w), np.uint8)
            a[first] = 3
            a[second] = 255
            yield f"threshold-word-{first}-{second}-{h}x{w}", a
        for cores in [4, 8, 16, 32]:
            for conn in [4, 8]:
                scale = 1 if conn == 4 else 2
                rows = (h + scale - 1) // scale
                n = min(cores, rows)
                seam = (rows // n) * scale
                for dx in [-1, 0, 1]:
                    a = np.zeros((h, w), np.uint8)
                    a[seam - 1, edge] = 3
                    a[seam, edge + dx] = 9
                    yield f"threshold-seam-{cores}-{conn}-{dx}-{h}x{w}", a


def micro():
    rng = np.random.default_rng(2026112717)
    for h, w in [
        (16, 16),
        (32, 32),
        (33, 65),
        (63, 65),
        (64, 64),
        (65, 67),
        (127, 129),
        (128, 128),
        (129, 131),
        (255, 257),
        (256, 256),
    ]:
        y, x = np.indices((h, w))
        patterns = {
            "zero": np.zeros((h, w), np.uint8),
            "full": np.full((h, w), 255, np.uint8),
            "checker": ((x + y) % 2 * 7).astype(np.uint8),
            "islands": (((x % 2 == 0) & (y % 2 == 0)) * 19).astype(np.uint8),
        }
        for d in [10, 50]:
            patterns[f"random{d}"] = (rng.random((h, w)) < d / 100).astype(
                np.uint8
            ) * 37
        snake = np.zeros((h, w), np.uint8)
        snake[::2] = 1
        for y in range(1, h, 2):
            snake[y, w - 1 if (y // 2) % 2 == 0 else 0] = 255
        patterns["snake"] = snake
        for name, image in patterns.items():
            yield f"micro-{name}-{h}x{w}", image


def hybrid_routes():
    rng = np.random.default_rng(2026112802)
    for h, w in [(513, 515), (1025, 1027), (1089, 1025), (1089, 2049)]:
        background = (rng.random((h, w)) < 0.5).astype(np.uint8) * 37
        for layout in ["full-context", "top-half-context"]:
            for kind in [
                "checker-aligned",
                "islands-aligned",
                "checker-tail",
                "islands-tail",
                "corner",
                "dma-cut",
            ]:
                a = background.copy()
                if layout == "top-half-context":
                    a[h // 2 :] = 0
                if kind in ["corner", "dma-cut"]:
                    y = 32 if kind == "corner" else 512
                    x = (
                        64
                        if kind == "corner"
                        else (2048 if w > 2048 else (1024 if w > 1024 else 64))
                    )
                    a[y - 3 : min(h, y + 3), x - 3 : x + 3] = 0
                    a[y - 1, x - 1] = 255
                    a[y, x] = 128
                else:
                    y = x = 448 if "aligned" in kind else 449
                    a[y - 3 : min(h, y + 67), x - 3 : min(w, x + 67)] = 0
                    if kind.startswith("checker"):
                        a[y : y + 64, x : x + 64] = (
                            np.indices((64, 64)).sum(axis=0) % 2
                        ).astype(np.uint8) * 129
                    else:
                        a[y : y + 64 : 2, x : x + 64 : 2] = 129
                yield f"hybrid-route-{layout}-{kind}-{h}x{w}", a


def tile_edges_wide():
    for h, w, ph, pw, y, x in [
        (65, 131, 3, 3, 7, 127),
        (65, 67, 3, 3, 15, 63),
        (513, 515, 3, 3, 255, 255),
        (513, 515, 3, 3, 255, 319),
    ]:
        rng = np.random.default_rng(7331 + h)
        base = (rng.random((h, w)) < 0.5).astype(np.uint8) * 197
        base[y - 3 : y + ph + 3, x - 3 : x + pw + 3] = 0
        for mask in range(1 << (ph * pw)):
            a = base.copy()
            a[y : y + ph, x : x + pw] = np.array(
                [(mask >> k) & 1 for k in range(ph * pw)], np.uint8
            ).reshape(ph, pw) * (1 + mask % 255)
            yield f"tile-corner-{h}x{w}-{y}-{x}-{mask}", a
    rng = np.random.default_rng(8119)
    base = (rng.random((1089, 1025)) < 0.5).astype(np.uint8) * 131
    for y, x in [
        (511, 1023),
        (512, 1023),
        (1023, 511),
        (1023, 1023),
        (31, 31),
        (63, 63),
    ]:
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            a = base.copy()
            a[max(0, y - 3) : min(1089, y + 5), max(0, x - 4) : min(1025, x + 5)] = 0
            a[y, x] = 3
            a[y + dy, x + dx] = 249
            yield f"tile-long-seam-{y}-{x}-{dy}-{dx}", a
    # A maximal local graph inside a generally dense image. Surrounding edges
    # prevent the global isolated-pixel path from hiding local node capacity.
    rng = np.random.default_rng(8130)
    base = (rng.random((515, 517)) < 0.5).astype(np.uint8) * 31
    yy, xx = np.indices((64, 64))
    for name, patch in [
        ("checker", ((xx + yy) % 2 * 255).astype(np.uint8)),
        ("islands", (((xx % 2 == 0) & (yy % 2 == 0)) * 249).astype(np.uint8)),
    ]:
        for y, x in [(0, 0), (192, 192), (448, 448), (449, 449)]:
            a = base.copy()
            a[max(0, y - 3) : y + 67, max(0, x - 3) : x + 67] = 0
            a[y : y + 64, x : x + 64] = patch
            yield f"tile-capacity-{name}-{y}-{x}", a


def root_batch():
    rng = np.random.default_rng(2026112809)
    h, w = 1025, 1027
    base = (rng.random((h, w)) < 0.5).astype(np.uint8) * 37
    yy, xx = np.indices((32, 64))
    for kind, counts in [
        ("checker", [510, 511, 512, 1024]),
        ("islands", [510, 511, 512]),
        ("full", [2048]),
    ]:
        eligible = (
            (yy + xx) % 2 == 0
            if kind == "checker"
            else (
                (yy % 2 == 0) & (xx % 2 == 0)
                if kind == "islands"
                else np.ones((32, 64), bool)
            )
        )
        indices = np.flatnonzero(eligible)
        for count in counts:
            patch = np.zeros((32, 64), np.uint8)
            patch.ravel()[indices[:count]] = 173
            a = base.copy()
            a[61:99, 61:131] = 0
            a[64:96, 64:128] = patch
            yield f"root-batch-{kind}-{count}-{h}x{w}", a


def thin_dispatch():
    rng = np.random.default_rng(2026112801)
    shapes = [
        (1, 255),
        (1, 256),
        (1, 4095),
        (1, 4096),
        (255, 1),
        (256, 1),
        (4095, 1),
        (4096, 1),
        (2, 2047),
        (2, 2048),
        (2047, 2),
        (2048, 2),
        (4, 4095),
        (4, 4096),
        (4095, 4),
        (4096, 4),
        (16, 4095),
        (16, 4096),
        (4095, 16),
        (4096, 16),
    ]
    for h, w in shapes:
        y, x = np.indices((h, w))
        patterns = {
            "zero": np.zeros((h, w), np.uint8),
            "full": np.full((h, w), 173, np.uint8),
            "checker": ((x + y) % 2 * 19).astype(np.uint8),
            "islands": (((x % 2 == 0) & (y % 2 == 0)) * 255).astype(np.uint8),
            "random50": (rng.random((h, w)) < 0.5).astype(np.uint8) * 7,
        }
        snake = np.zeros((h, w), np.uint8)
        snake[::2, :] = 3
        for row in range(1, h, 2):
            snake[row, w - 1 if (row // 2) % 2 == 0 else 0] = 253
        patterns["snake"] = snake
        pair = np.zeros((h, w), np.uint8)
        pair.flat[-2:] = [7, 255]
        patterns["last_pair"] = pair
        endpoints = np.zeros((h, w), np.uint8)
        endpoints.flat[0] = 2
        endpoints.flat[-1] = 137
        patterns["endpoints"] = endpoints
        for name, image in patterns.items():
            yield f"thin-dispatch-{name}-{h}x{w}", image


def heterogeneous_scale():
    rng = np.random.default_rng(2026112802)
    for h, w in [
        (512, 512),
        (640, 640),
        (768, 768),
        (1023, 1025),
        (1024, 1024),
        (1080, 1920),
    ]:
        base = (rng.random((h, w)) < 0.5).astype(np.uint8) * 19
        yield f"heterogeneous-scale-random50-{h}x{w}", base
        left = base.copy()
        left[:, w // 2 :] = 173
        yield f"heterogeneous-scale-left-half-{h}x{w}", left
        quarters = base.copy()
        quarters[: h // 2, : w // 2] = 0
        quarters[h // 2 :, w // 2 :] = 255
        yield f"heterogeneous-scale-quarters-{h}x{w}", quarters
        top = base.copy()
        top[h // 2 :, :] = 0
        yield f"heterogeneous-scale-top-half-{h}x{w}", top


def line_seams():
    for pattern in range(256):
        line = np.repeat(
            np.array(
                [19 + 23 * i if (pattern >> i) & 1 else 0 for i in range(8)],
                dtype=np.uint8,
            ),
            32,
        )
        for notch in (False, True):
            x = line.copy()
            if notch:
                x[[13, 31, 64, 111, 128, 207, 241]] = 0
            for vertical in (False, True):
                yield (
                    f"line-seams-{pattern}-{int(notch)}-{int(vertical)}",
                    x.reshape((256, 1) if vertical else (1, 256)).copy(),
                )


def isolated_random():
    rng = np.random.default_rng(2026112803)
    for h, w in [(1024, 1024), (1025, 1027), (2049, 513)]:
        y, x = np.indices((h, w))
        for name, allowed in [
            ("grid2", (y % 2 == 0) & (x % 2 == 0)),
            ("grid3", (y % 3 == 0) & (x % 3 == 0)),
            ("checker4", (y + x) % 2 == 0),
        ]:
            values = rng.integers(1, 256, (h, w), dtype=np.uint8)
            selected = allowed & (rng.random((h, w)) < 0.75)
            image = np.where(selected, values, 0).astype(np.uint8)
            yield f"isolated-random-{name}-{h}x{w}", image


def line_vector():
    rng = np.random.default_rng(2026112803)
    for length in (2047, 2048, 2049):
        for vertical in (False, True):
            shape = (length, 1) if vertical else (1, length)
            full = np.full(shape, 173, np.uint8)
            hole = full.copy()
            hole.flat[length // 2] = 0
            random = (rng.random(shape) < 0.5).astype(np.uint8) * 251
            for name, value in [
                ("random50", random),
                ("full", full),
                ("onehole", hole),
            ]:
                yield f"line-vector-{name}-{shape[0]}x{shape[1]}", value


def segment_geometry():
    rng = np.random.default_rng(2026112804)
    basic = [
        (256, 1024),
        (128, 2048),
        (64, 4096),
        (512, 512),
        (528, 512),
        (560, 512),
        (576, 512),
        (640, 640),
    ]
    shapes = sorted(set(basic + [(w, h) for h, w in basic]))
    for h, w in shapes:
        random = (rng.random((h, w)) < 0.5).astype(np.uint8) * 173
        left = random.copy()
        left[:, w // 2 :] = 251
        quarters = random.copy()
        quarters[: h // 2, : w // 2] = 0
        quarters[h // 2 :, w // 2 :] = 251
        top = random.copy()
        top[h // 2 :, :] = 0
        for name, value in [
            ("random50", random),
            ("left-half", left),
            ("quarters", quarters),
            ("top-half", top),
        ]:
            yield f"segment-geometry-{name}-{h}x{w}", value


def small_uniform():
    rng = np.random.default_rng(2026112804)
    for shape in ((15, 17), (16, 16), (17, 17), (63, 65), (64, 64), (17, 241)):
        zero = np.zeros(shape, np.uint8)
        full = rng.integers(1, 256, size=shape, dtype=np.uint8)
        hole = full.copy()
        hole.flat[hole.size // 2] = 0
        last_hole = full.copy()
        last_hole.flat[-1] = 0
        last_pixel = zero.copy()
        last_pixel.flat[-1] = 251
        for name, value in [
            ("zero", zero),
            ("full", full),
            ("hole", hole),
            ("last-hole", last_hole),
            ("last-pixel", last_pixel),
        ]:
            yield f"small-uniform-{name}-{shape[0]}x{shape[1]}", value


def edge_word():
    for size in (32, 64):
        for index, prefix in enumerate(
            (
                (0, 0, 1, 127, 0, 0, 0, 0),
                (0, 0, 128, 255, 0, 0, 0, 0),
                (128, 0, 255, 0, 127, 0, 1, 0),
                (0, 0, 0, 0, 0, 0, 0, 128),
            )
        ):
            value = np.zeros((size, size), np.uint8)
            value[::2, ::2] = 251
            value[0, :8] = prefix
            yield f"edge-word-{index}-{size}x{size}", value


def simple_line():
    for length in (257, 2049, 4096):
        for vertical in (False, True):
            shape = (length, 1) if vertical else (1, length)
            for count in (1, 4, 5):
                value = np.zeros(shape, np.uint8)
                value.flat[63:66] = 173
                if count >= 4:
                    value.flat[0:2] = (1, 255)
                    value.flat[127:130] = 128
                    value.flat[-2:] = (127, 251)
                if count == 5:
                    value.flat[length * 2 // 3] = 7
                yield f"simple-line-runs{count}-{shape[0]}x{shape[1]}", value


def static_matrix():
    rng = np.random.default_rng(2026112801)
    for h, w in [(1023, 1025), (1024, 1024), (512, 2047), (512, 2048)]:
        y, x = np.indices((h, w))
        random = (rng.random((h, w)) < 0.5).astype(np.uint8) * 197
        patterns = {"random50": random, "checker": ((x + y) % 2 * 255).astype(np.uint8)}
        half = random.copy()
        half[: h // 2] = 23
        patterns["half_uniform"] = half
        seam = random.copy()
        seam[29:36, 60:68] = 0
        seam[31, 63] = 19
        seam[32, 64] = 251
        patterns["diagonal_seam"] = seam
        for name, image in patterns.items():
            yield f"matrix-gate-{name}-{h}x{w}", image


def prefix_reuse():
    entries = [
        (8, 128, "word_edge"),
        (8, 128, "row_wrap"),
        (16, 64, "row_wrap"),
        (8, 129, "second_row"),
        (32, 128, "diagonal"),
        (33, 128, "large_word_edge"),
    ]
    for h, w, name in entries:
        image = np.zeros((h, w), np.uint8)
        if name in ["word_edge", "large_word_edge"]:
            image[0, 63] = 1
            image[0, 64] = 255
        elif name == "row_wrap":
            image[0, w - 1] = 19
            image[1, 0] = 251
        elif name == "second_row":
            image[1, 63] = 3
            image[1, 64] = 197
        else:
            image[0, 63] = 29
            image[1, 64] = 173
        yield f"prefix-reuse-{name}-{h}x{w}", image


def prefix_masks():
    for h in [8, 64]:
        for kind in ["full_prefix", "zero_prefix"]:
            image = np.zeros((h, 128), np.uint8)
            if kind == "full_prefix":
                image[0, :] = 255
                image[-1, -1] = 19
            else:
                image[1, ::2] = 173
                image[2, 63:65] = [3, 197]
            yield f"prefix-masks-{kind}-{h}x128", image


def line_refinements():
    for n in (256, 257, 383, 384, 4095, 4096):
        for vertical in (False, True):
            shape = (n, 1) if vertical else (1, n)
            for layout in ("mixed", "zero", "one"):
                for runs in (4, 5, 8, 9, 16, 17):
                    x = np.full(n, 173 if layout == "one" else 0, np.uint8)
                    if layout == "one":
                        holes = np.linspace(128, n - 2, runs - 1, dtype=int)
                        x[holes] = 0
                    else:
                        starts = np.linspace(
                            128 if layout == "zero" else 0, n - 2, runs, dtype=int
                        )
                        x[starts] = 1
                        x[starts + 1] = 255
                    # Check graph topology independently of the operator/golden.
                    fg = x != 0
                    assert np.count_nonzero(fg & ~np.r_[False, fg[:-1]]) == runs
                    yield (
                        f"line-refine-{layout}-runs{runs}-{shape[0]}x{shape[1]}",
                        x.reshape(shape),
                    )
            for density in (1, 5, 10, 50):
                rng = np.random.default_rng(n * 101 + density)
                x = ((rng.random(n) < density / 100) * rng.integers(1, 256, n)).astype(
                    np.uint8
                )
                yield (
                    f"line-refine-random{density}-{shape[0]}x{shape[1]}",
                    x.reshape(shape),
                )
            for prefix in (0, 173):
                x = np.full(n, prefix, np.uint8)
                x[128:] = (np.arange(128, n) % 2 * 251).astype(np.uint8)
                yield (
                    f"line-refine-prefix{prefix}-dense-tail-{shape[0]}x{shape[1]}",
                    x.reshape(shape),
                )
                x = np.full(n, prefix, np.uint8)
                x[-1] = 251 if prefix == 0 else 0
                yield (
                    f"line-refine-prefix{prefix}-last-byte-{shape[0]}x{shape[1]}",
                    x.reshape(shape),
                )


COUNTS = {
    "byte_domain": 72,
    "dispatch": 156,
    "uniform": 21,
    "density": 26,
    "geometry": 36,
    "threshold": 279,
    "micro": 77,
    "hybrid_routes": 48,
    "tile_edges_wide": 2080,
    "root_batch": 8,
    "thin_dispatch": 160,
    "heterogeneous_scale": 24,
    "line_seams": 1024,
    "isolated_random": 9,
    "line_vector": 18,
    "segment_geometry": 56,
    "small_uniform": 30,
    "edge_word": 8,
    "simple_line": 18,
    "static_matrix": 16,
    "prefix_reuse": 6,
    "prefix_masks": 4,
    "line_refinements": 312,
}
GENERATORS = {
    "byte_domain": byte_domain,
    "dispatch": dispatch,
    "uniform": uniform,
    "density": density,
    "geometry": geometry,
    "threshold": threshold,
    "micro": micro,
    "hybrid_routes": hybrid_routes,
    "tile_edges_wide": tile_edges_wide,
    "root_batch": root_batch,
    "thin_dispatch": thin_dispatch,
    "heterogeneous_scale": heterogeneous_scale,
    "line_seams": line_seams,
    "isolated_random": isolated_random,
    "line_vector": line_vector,
    "segment_geometry": segment_geometry,
    "small_uniform": small_uniform,
    "edge_word": edge_word,
    "simple_line": simple_line,
    "static_matrix": static_matrix,
    "prefix_reuse": prefix_reuse,
    "prefix_masks": prefix_masks,
    "line_refinements": line_refinements,
}
