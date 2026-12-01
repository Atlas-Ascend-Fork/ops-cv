#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""External same-function CPU baseline; never described as NPU fusion speedup."""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "st"))
from run import cases, golden, verify

p = argparse.ArgumentParser()
p.add_argument("--output", required=True)
p.add_argument("--rounds", type=int, default=2)
p.add_argument(
    "--algorithms",
    nargs="+",
    choices=["DEFAULT", "SAUF", "BBDT"],
    default=["DEFAULT", "SAUF", "BBDT"],
)
p.add_argument(
    "--suite",
    choices=["benchmark", "micro", "thin_dispatch", "line_refinements"],
    default="benchmark",
)
p.add_argument(
    "--reuse-outputs",
    action="store_true",
    help="Reuse native output arrays, matching warmed NPU output allocation",
)
p.add_argument(
    "--cpu-affinity",
    help="Comma-separated CPU IDs for reproducible single-NUMA-node measurement",
)
a = p.parse_args()
assert a.rounds > 0
if a.cpu_affinity:
    selected = {int(v) for v in a.cpu_affinity.split(",")}
    assert selected and selected <= os.sched_getaffinity(0), (
        "CPU affinity outside permitted process set"
    )
    os.sched_setaffinity(0, selected)
report = dict(
    suite=a.suite,
    library="OpenCV",
    version=cv2.__version__,
    numpy=np.__version__,
    cpu=platform.processor(),
    affinity=sorted(os.sched_getaffinity(0)),
    default_threads=cv2.getNumThreads(),
    api="connectedComponentsWithStatsWithAlgorithm",
    reuse_outputs=a.reuse_outputs,
    warmup=2,
    measured=5,
    rounds=a.rounds,
    executed=0,
    failed=0,
    skipped=0,
    cases=[],
)
try:
    for conn in [4, 8]:
        for name, image in cases(a.suite):
            h, w = image.shape
            c = 1 + ((h * w + 1) // 2 if conn == 4 else ((h + 1) // 2) * ((w + 1) // 2))
            ref = golden(image, conn)
            padded_stats = np.empty((c, 5), np.int32)
            padded_centroids = np.empty((c, 2), np.float32)
            for threads in [1, 8]:
                cv2.setNumThreads(threads)
                for algo_name in a.algorithms:
                    algo = {
                        "DEFAULT": cv2.CCL_DEFAULT,
                        "SAUF": cv2.CCL_SAUF,
                        "BBDT": cv2.CCL_BBDT,
                    }[algo_name]
                    entry = dict(
                        id=name,
                        connectivity=conn,
                        shape=[h, w],
                        algorithm=algo_name,
                        threads=threads,
                        input_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                        native_ms=[],
                        adapted_ms=[],
                    )
                    report["executed"] += 1
                    try:
                        count, labels, stats, centroids = (
                            cv2.connectedComponentsWithStatsWithAlgorithm(
                                image, conn, cv2.CV_32S, algo
                            )
                        )
                        addresses = [v.ctypes.data for v in [labels, stats, centroids]]
                        for rnd in range(a.rounds):
                            native = []
                            adapted = []
                            for repeat in range(7):
                                start = time.perf_counter_ns()
                                count, labels, stats, centroids = (
                                    cv2.connectedComponentsWithStatsWithAlgorithm(
                                        image,
                                        conn,
                                        cv2.CV_32S,
                                        algo,
                                        *(
                                            [labels, stats, centroids]
                                            if a.reuse_outputs
                                            else []
                                        ),
                                    )
                                )
                                core = time.perf_counter_ns()
                                padded_stats.fill(0)
                                padded_centroids.fill(0)
                                padded_stats[:count] = stats
                                padded_centroids[:count] = centroids
                                end = time.perf_counter_ns()
                                native.append((core - start) / 1e6)
                                adapted.append((end - start) / 1e6)
                            if a.reuse_outputs:
                                assert addresses == [
                                    v.ctypes.data for v in [labels, stats, centroids]
                                ], "OpenCV replaced reused output buffers"
                            verify(
                                image,
                                (count, labels, padded_stats, padded_centroids),
                                ref,
                            )
                            entry["native_ms"].append(native)
                            entry["adapted_ms"].append(adapted)
                        entry.update(status="PASS", count=count)
                        print(
                            "PASS",
                            name,
                            conn,
                            threads,
                            algo_name,
                            "native_ms",
                            native[-1],
                            flush=True,
                        )
                    except Exception as e:
                        report["failed"] += 1
                        entry.update(status="FAIL", error=repr(e))
                        raise
                    finally:
                        report["cases"].append(entry)
            Path(a.output).write_text(json.dumps(report, indent=2))
    assert (
        report["executed"]
        == {
            "benchmark": 140,
            "micro": 308,
            "thin_dispatch": 640,
            "line_refinements": 1248,
        }[a.suite]
        * len(a.algorithms)
        and report["failed"] == 0
    )
finally:
    Path(a.output).write_text(json.dumps(report, indent=2))
print(json.dumps({k: report[k] for k in ["executed", "failed", "skipped"]}))
