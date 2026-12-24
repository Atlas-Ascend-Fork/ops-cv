#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Production ACLNN regression; independent SciPy pixel-graph golden."""

import argparse
import importlib.util
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy import ndimage


def golden(image, conn):
    labels, n = ndimage.label(
        image != 0, ndimage.generate_binary_structure(2, 1 if conn == 4 else 2)
    )
    n += 1
    flat = labels.ravel()
    area = np.bincount(flat, minlength=n).astype(np.int64)
    ys, xs = np.indices(image.shape, dtype=np.int64)
    sx, sy = np.zeros(n, np.int64), np.zeros(n, np.int64)
    np.add.at(sx, flat, xs.ravel())
    np.add.at(sy, flat, ys.ravel())
    left = np.full(n, 2147483647, np.int64)
    top = left.copy()
    right = np.full(n, -1, np.int64)
    bottom = right.copy()
    np.minimum.at(left, flat, xs.ravel())
    np.minimum.at(top, flat, ys.ravel())
    np.maximum.at(right, flat, xs.ravel())
    np.maximum.at(bottom, flat, ys.ravel())
    stats = np.stack([left, top, right - left + 1, bottom - top + 1, area], axis=1)
    centroids = np.full((n, 2), np.nan, np.float64)
    valid = area != 0
    centroids[valid, 0] = sx[valid] / area[valid]
    centroids[valid, 1] = sy[valid] / area[valid]
    stats[~valid] = [-1, 2147483647, 0, 0, 0]
    return n, labels, stats, centroids


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify(image, actual, expected):
    n, labels, stats, centroids = actual
    nr, lr, sr, cr = expected
    require(n == nr, ("count", n, nr))
    require(np.all((labels >= 0) & (labels < n)), "out-of-range label")
    require(np.array_equal(labels == 0, image == 0), "background")
    ids, first = np.unique(labels, return_index=True)
    require(
        np.array_equal(ids, np.arange(n) if np.any(image == 0) else np.arange(1, n)),
        "non-contiguous labels",
    )
    mapping = np.zeros(n, np.int32)
    mapping[ids] = lr.ravel()[first]
    require(len(np.unique(mapping)) == n, "not a bijection")
    require(np.array_equal(mapping[labels], lr), "split/merged component")
    require(np.array_equal(stats[:n], sr[mapping]), "integer stats")
    ref = cr[mapping]
    require(np.array_equal(np.isnan(centroids[:n]), np.isnan(ref)), "NaNs")
    finite = np.isfinite(ref)
    require(np.isfinite(centroids[:n][finite]).all(), "unexpected nonfinite")
    error = np.abs(centroids[:n][finite].astype(np.float64) - ref[finite])
    if not np.all(error <= 1e-4 + 1e-6 * np.abs(ref[finite])):
        raise AssertionError(("centroid", error.max()))
    require(
        not np.any(stats[n:]) and not np.any(centroids[n:]), "nonzero capacity tail"
    )
    return float(error.max(initial=0))


EXTRA_SUITES = [
    "byte_domain",
    "dispatch",
    "uniform",
    "density",
    "geometry",
    "threshold",
    "micro",
    "hybrid_routes",
    "tile_edges_wide",
    "root_batch",
    "thin_dispatch",
    "heterogeneous_scale",
    "line_seams",
    "isolated_random",
    "line_vector",
    "segment_geometry",
    "small_uniform",
    "edge_word",
    "simple_line",
    "static_matrix",
    "prefix_reuse",
    "prefix_masks",
    "line_refinements",
]
_extra = None


def load_extra():
    global _extra
    if _extra is None:
        spec = importlib.util.spec_from_file_location(
            "ccstats_extra_cases", Path(__file__).with_name("extra_cases.py")
        )
        _extra = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_extra)
    return _extra


def cases(suite):
    if suite not in EXTRA_SUITES and suite not in {
        "smoke",
        "full",
        "large",
        "exhaustive",
        "isolated",
        "pair_edges",
        "stability",
        "benchmark",
    }:
        raise ValueError(f"Unknown suite: {suite}")
    if suite in EXTRA_SUITES:
        yield from load_extra().GENERATORS[suite]()
        return
    if suite == "exhaustive":
        for bits in range(512):
            image = ((bits >> np.arange(9)) & 1).astype(np.uint8).reshape(3, 3)
            yield f"exhaustive-3x3-{bits}", image
        return
    if suite == "isolated":
        rng = np.random.default_rng(20261127)
        for h, w in [(1023, 1025), (1024, 1024), (1025, 1025), (1041, 1031)]:
            y, x = np.indices((h, w))
            images = {
                "zero": np.zeros((h, w), np.uint8),
                "checker": ((x + y) % 2 * 7).astype(np.uint8),
                "islands": (((x % 2 == 0) & (y % 2 == 0)) * 19).astype(np.uint8),
                "grid3": (((x % 3 == 0) & (y % 3 == 0)) * 255).astype(np.uint8),
                "sparse": (rng.random((h, w)) < 0.0005).astype(np.uint8) * 33,
            }
            single = np.zeros((h, w), np.uint8)
            single[h // 2, w // 2] = 2
            images["single"] = single
            horizontal = np.zeros((h, w), np.uint8)
            horizontal[h // 2, 63:65] = 255
            images["word_edge"] = horizontal
            for conn in [4, 8]:
                rows = h if conn == 4 else (h + 1) // 2
                seam = rows // 40 * (1 if conn == 4 else 2)
                for diagonal in [False, True]:
                    edge = np.zeros((h, w), np.uint8)
                    edge[seam - 1, 63] = 3
                    edge[seam, 64 if diagonal else 63] = 9
                    images[f"seam{conn}-diagonal{int(diagonal)}"] = edge
                reverse = np.zeros((h, w), np.uint8)
                reverse[seam - 1, 64] = 3
                reverse[seam, 63] = 9
                images[f"seam{conn}-diagonal_reverse"] = reverse
            for name, image in images.items():
                yield f"isolated-{name}-{h}x{w}", image
        return
    if suite == "pair_edges":
        # All possible cross-pair graphs at four rows; word-edge embeddings
        # retain empty gaps and prevent false adjacency across run boundaries.
        for bits in range(4096):
            image = ((bits >> np.arange(12)) & 1).astype(np.uint8).reshape(4, 3)
            yield f"pair-exhaustive-4x3-{bits}", image
        for offset in [61, 62, 63, 64, 125, 126]:
            for bits in [
                1,
                8,
                64,
                512,
                0x555,
                0xAAA,
                0x249,
                0x924,
                0x486,
                0x369,
                0xFFF,
            ]:
                image = np.zeros((4, 131), np.uint8)
                image[:, offset : offset + 3] = (
                    ((bits >> np.arange(12)) & 1).astype(np.uint8).reshape(4, 3)
                )
                yield f"pair-word-edge-{offset}-{bits}", image
        return
    if suite == "stability":
        for seed in [1, 17, 20261126, 4294967295]:
            rng = np.random.default_rng(seed)
            for h, w in [(65, 67), (129, 131), (513, 769)]:
                for density in [0.1, 0.5, 0.9]:
                    image = (rng.random((h, w)) < density).astype(np.uint8)
                    for variant, a in [
                        ("base", image),
                        ("flip", image[::-1, ::-1]),
                        ("transpose", image.T),
                    ]:
                        yield (
                            f"seed{seed}-{h}x{w}-{density}-{variant}",
                            np.ascontiguousarray(a),
                        )
        return
    shapes = [
        (1, 1),
        (1, 17),
        (17, 1),
        (2, 3),
        (3, 2),
        (7, 9),
        (31, 33),
        (32, 64),
        (33, 65),
        (65, 67),
        (127, 129),
    ]
    if suite == "full":
        shapes += [(256, 257), (511, 513), (1080, 1920)]
    if suite == "large":
        shapes = [(4096, 4096), (2160, 3840), (4096, 1), (1, 4096)]
    if suite == "smoke":
        shapes = [(3, 3), (33, 65), (127, 129)]
    if suite == "benchmark":
        shapes = [(32, 32), (256, 256), (512, 512), (1080, 1920), (2160, 3840)]
    rng = np.random.default_rng(20261126)
    for h, w in shapes:
        y, x = np.indices((h, w))
        patterns = {
            "zero": np.zeros((h, w), np.uint8),
            "full": np.full((h, w), 255, np.uint8),
            "checker": ((x + y) % 2 * 255).astype(np.uint8),
            "islands": (((x % 2 == 0) & (y % 2 == 0)) * 255).astype(np.uint8),
            "diagonal": ((x == y) * 255).astype(np.uint8),
            "border": (
                ((x == 0) | (y == 0) | (x == w - 1) | (y == h - 1)) * 255
            ).astype(np.uint8),
        }
        for density in [10, 50, 90]:
            patterns[f"random{density}"] = (rng.random((h, w)) < density / 100).astype(
                np.uint8
            ) * 255
        snake = np.zeros((h, w), np.uint8)
        snake[::2, :] = 1
        for yy in range(1, h, 2):
            snake[yy, w - 1 if (yy // 2) % 2 == 0 else 0] = 255
        patterns["snake"] = snake
        single = np.zeros((h, w), np.uint8)
        single[h // 2, w // 2] = 2
        patterns["single"] = single
        varied = rng.integers(1, 256, (h, w), dtype=np.uint8)
        varied[patterns["random50"] == 0] = 0
        patterns["nonbinary"] = varied
        if suite == "smoke":
            patterns = {
                k: patterns[k] for k in ["zero", "full", "islands", "random50", "snake"]
            }
        if suite == "benchmark":
            patterns = {
                k: patterns[k]
                for k in [
                    "zero",
                    "full",
                    "checker",
                    "islands",
                    "random10",
                    "random50",
                    "snake",
                ]
            }
        for name, image in patterns.items():
            yield f"{name}-{h}x{w}", image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--library", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--suite",
        choices=[
            "smoke",
            "full",
            "large",
            "benchmark",
            "exhaustive",
            "stability",
            "pair_edges",
            "isolated",
        ]
        + EXTRA_SUITES,
        default="smoke",
    )
    p.add_argument(
        "--case-filter", default="", help="Only case IDs containing this string"
    )
    p.add_argument("--connectivity", type=int, nargs="+", choices=[4, 8], default=[8])
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    require(args.repeats > 0, "repeats must be positive")
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    require(
        visible.isascii() and visible.isdecimal() and int(visible) <= 2147483647,
        "select one authorized physical device explicitly",
    )
    lib = ctypes.CDLL(str(Path(args.library).resolve()))
    ptr = ctypes.c_void_p
    lib.cc_run.argtypes = [
        ptr,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ptr,
        ptr,
        ptr,
        ptr,
        ctypes.c_int,
        ptr,
        ptr,
    ]
    lib.cc_run.restype = ctypes.c_int
    report = {
        "suite": args.suite,
        "library": str(Path(args.library).resolve()),
        "library_sha256": hashlib.sha256(Path(args.library).read_bytes()).hexdigest(),
        "test_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": sys.executable,
        "process_id": os.getpid(),
        "vendor": os.environ.get("ASCEND_CUSTOM_OPP_PATH"),
        "visible_device": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "executed": 0,
        "failed": 0,
        "skipped": 0,
        "cases": [],
    }
    if args.suite in EXTRA_SUITES:
        report["extra_source_sha256"] = hashlib.sha256(
            Path(__file__).with_name("extra_cases.py").read_bytes()
        ).hexdigest()
    initialized = False
    try:
        init_rc = lib.cc_init()
        require(init_rc == 0, f"cc_init failed: {init_rc}")
        initialized = True
        for conn in args.connectivity:
            for name, image in cases(args.suite):
                if args.case_filter not in name:
                    continue
                h, w = image.shape
                c = 1 + (
                    (h * w + 1) // 2 if conn == 4 else ((h + 1) // 2) * ((w + 1) // 2)
                )
                count = np.zeros(1, np.int32)
                labels = np.empty_like(image, np.int32)
                stats = np.empty((c, 5), np.int32)
                centroids = np.empty((c, 2), np.float32)
                event = np.empty(args.repeats, np.float32)
                wall = np.empty(args.repeats, np.float64)
                entry = {
                    "id": name,
                    "connectivity": conn,
                    "shape": [h, w],
                    "input_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                }
                report["executed"] += 1
                try:
                    reference = golden(image, conn)

                    def invoke(repeats, ev, ew):
                        return lib.cc_run(
                            image.ctypes.data,
                            h,
                            w,
                            conn,
                            count.ctypes.data,
                            labels.ctypes.data,
                            stats.ctypes.data,
                            centroids.ctypes.data,
                            repeats,
                            ev.ctypes.data,
                            ew.ctypes.data,
                        )

                    entry["measurement_start_utc_ns"] = time.time_ns()
                    run_rc = invoke(args.repeats, event, wall)
                    entry["measurement_end_utc_ns"] = time.time_ns()
                    require(run_rc == 0, "runtime failure")
                    if "loaded_libraries" not in report:
                        paths = sorted(
                            {
                                line.split()[-1]
                                for line in Path("/proc/self/maps")
                                .read_text()
                                .splitlines()
                                if any(
                                    s in line
                                    for s in [
                                        "libcust_opapi",
                                        "liboptiling",
                                        "libcust_opmaster",
                                        "libascendcl",
                                        "libruntime",
                                    ]
                                )
                            }
                        )
                        report["loaded_libraries"] = {
                            p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                            for p in paths
                            if Path(p).is_file()
                        }
                        tiling_library = (
                            Path(report["vendor"])
                            / "op_impl/ai_core/tbe/op_tiling/liboptiling.so"
                        ).resolve(strict=True)
                        require(
                            str(tiling_library) in report["loaded_libraries"],
                            "expected private tiling library not mapped",
                        )
                        report["tiling_library"] = str(tiling_library)
                    error = verify(
                        image, (int(count[0]), labels, stats, centroids), reference
                    )
                    saved = [a.copy() for a in [count, labels, stats, centroids]]
                    entry["determinism_start_utc_ns"] = time.time_ns()
                    deterministic_rc = invoke(
                        1, np.empty(1, np.float32), np.empty(1, np.float64)
                    )
                    entry["determinism_end_utc_ns"] = time.time_ns()
                    require(deterministic_rc == 0, "determinism run failed")
                    require(
                        all(
                            np.array_equal(a, b, equal_nan=True)
                            for a, b in zip(saved, [count, labels, stats, centroids])
                        ),
                        "nondeterministic",
                    )
                    entry.update(
                        status="PASS",
                        count=int(count[0]),
                        centroid_max_abs=error,
                        event_ms=event.tolist(),
                        end_to_end_ms=wall.tolist(),
                    )
                    print(
                        f"PASS {name} c={conn} K={count[0]} event_ms={event[-1]:.6f}",
                        flush=True,
                    )
                except Exception as e:
                    report["failed"] += 1
                    entry.update(status="FAIL", error=repr(e))
                    raise
                finally:
                    report["cases"].append(entry)
                    # Large exhaustive suites must not rewrite megabytes after
                    # every tiny kernel. Failures and finalization always flush.
                    if report["failed"] or report["executed"] % 64 == 0:
                        Path(args.output).write_text(json.dumps(report, indent=2))
        require(
            report["executed"] > 0 and report["failed"] == 0,
            "no cases executed or failed cases present",
        )
        if args.suite in EXTRA_SUITES and not args.case_filter:
            require(
                report["executed"]
                == load_extra().COUNTS[args.suite] * len(args.connectivity),
                "unexpected number of cases",
            )

    finally:
        if initialized:
            rc = lib.cc_finalize()
            report["finalize_rc"] = rc
            if rc:
                report["failed"] += 1
        Path(args.output).write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {k: report[k] for k in ["executed", "failed", "skipped", "finalize_rc"]}
        ),
        flush=True,
    )
    return bool(report["failed"])


if __name__ == "__main__":
    sys.exit(main())
