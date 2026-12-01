#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compare complete external CCL+stats against verified device measurements."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def report_identity(report):
    return {
        key: report.get(key)
        for key in (
            "vendor",
            "library_sha256",
            "test_source_sha256",
            "loaded_libraries",
        )
    }


def read_kernel_rows(path, tag=None):
    rows = json.loads(Path(path).read_text())["rows"]
    if tag is not None:
        rows = [row for row in rows if row.get("tag") == tag]
    assert rows, "kernel summary has no selected rows"
    result = {}
    for row in rows:
        key = row["case_id"], row["connectivity"]
        assert key not in result, (
            "multiple kernel versions for one case; select --kernel-tag"
        )
        assert math.isfinite(row["kernel_task_us"]) and row["kernel_task_us"] > 0
        result[key] = row
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npu", nargs="+", required=True)
    p.add_argument("--opencv", required=True)
    p.add_argument("--kernel-summary", required=True)
    p.add_argument(
        "--kernel-tag", help="Select one version from a multi-version profiler summary"
    )
    p.add_argument("--output", required=True)
    args = p.parse_args()
    gpu = {}
    measurement_identity = None
    expected_device = None
    for path in args.npu:
        report = json.loads(Path(path).read_text())
        assert report["executed"] == len(report["cases"]) > 0
        assert report["failed"] == report["skipped"] == report["finalize_rc"] == 0
        device = report["visible_device"]
        assert isinstance(device, str) and device.isascii() and device.isdecimal()
        if expected_device is None:
            expected_device = device
        assert device == expected_device, "NPU rounds mix physical devices"
        identity = report_identity(report)
        assert (
            identity["vendor"]
            and identity["library_sha256"]
            and identity["loaded_libraries"]
        )
        if measurement_identity is None:
            measurement_identity = identity
        assert identity == measurement_identity, (
            "NPU rounds refer to different packages or test sources"
        )
        for x in report["cases"]:
            assert x["status"] == "PASS" and len(x["event_ms"]) == 7
            key = x["id"], x["connectivity"]
            dst = gpu.setdefault(
                key,
                dict(
                    shape=x["shape"],
                    count=x["count"],
                    sha=x["input_sha256"],
                    event=[],
                    wall=[],
                ),
            )
            assert (dst["shape"], dst["count"], dst["sha"]) == (
                x["shape"],
                x["count"],
                x["input_sha256"],
            )
            dst["event"] += x["event_ms"][2:]
            dst["wall"] += x["end_to_end_ms"][2:]
    cpu = json.loads(Path(args.opencv).read_text())
    assert (
        cpu["executed"] == len(cpu["cases"]) > 0
        and cpu["failed"] == cpu["skipped"] == 0
    )
    kernel = read_kernel_rows(args.kernel_summary, args.kernel_tag)
    assert kernel.keys() == gpu.keys(), "kernel and NPU measurement scopes differ"
    kernel_report = json.loads(Path(args.kernel_summary).read_text())
    if "visible_device" in kernel_report:
        assert kernel_report["visible_device"] == expected_device, (
            "profiler and NPU rounds mix physical devices"
        )
    kernel_identity = kernel_report.get("measurement_identity")
    identities = kernel_report.get("measurement_identities", {})
    if identities:
        selected_tag = args.kernel_tag or (
            next(iter(identities)) if len(identities) == 1 else None
        )
        assert selected_tag in identities, (
            "select the profiler measurement identity with --kernel-tag"
        )
        kernel_identity = identities[selected_tag]
    if kernel_identity is not None:
        assert kernel_identity == measurement_identity, (
            "kernel summary and NPU rounds refer to different packages"
        )
    rows = []
    for x in cpu["cases"]:
        key = x["id"], x["connectivity"]
        n = gpu[key]
        assert (
            x["status"] == "PASS"
            and x["shape"] == n["shape"]
            and x["input_sha256"] == n["sha"]
            and x["count"] == n["count"]
        )
        k = kernel[key]
        assert k["count"] == n["count"]
        if "input_sha256" in k:
            assert k["input_sha256"] == n["sha"]
        if "shape" in k:
            assert k["shape"] == n["shape"]
        elif "height" in k and "width" in k:
            assert [k["height"], k["width"]] == n["shape"]
        native = [v for r in x["native_ms"] for v in r[2:]]
        adapted = [v for r in x["adapted_ms"] for v in r[2:]]
        assert len(native) == cpu["rounds"] * cpu["measured"]
        rows.append(
            dict(
                case_id=key[0],
                connectivity=key[1],
                count=n["count"],
                algorithm=x["algorithm"],
                cpu_threads=x["threads"],
                input_sha256=n["sha"],
                cpu_native_ms=median(native),
                cpu_adapted_ms=median(adapted),
                cpu_native_min_ms=min(native),
                cpu_native_max_ms=max(native),
                cpu_adapted_min_ms=min(adapted),
                cpu_adapted_max_ms=max(adapted),
                npu_kernel_ms=kernel[key]["kernel_task_us"] / 1000,
                npu_event_ms=median(n["event"]),
                npu_end_to_end_ms=median(n["wall"]),
                native_over_npu_e2e=median(native) / median(n["wall"]),
                adapted_over_npu_e2e=median(adapted) / median(n["wall"]),
            )
        )
    target = Path(args.output)
    target.mkdir(parents=True, exist_ok=True)
    (target / "external-comparison.json").write_text(
        json.dumps(
            dict(
                cpu_version=cpu["version"],
                cpu_affinity=cpu["affinity"],
                cpu_reuse_outputs=cpu.get("reuse_outputs", False),
                opencv_report=str(Path(args.opencv).resolve()),
                baseline="OpenCV CPU; DEFAULT 1/8 threads are primary, SAUF/BBDT supplemental",
                note="Cross-device timing, not a fusion speedup. Native OpenCV has K rows and FP64 centroids; adapted has C rows and FP32.",
                npu_rounds=len(args.npu),
                cpu_rounds=cpu["rounds"],
                npu_measurement_identity=measurement_identity,
                visible_device=expected_device,
                kernel_identity_checked=kernel_identity is not None,
                rows=rows,
            ),
            indent=2,
        )
    )
    with (target / "external-comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# 外部同功能算子实测对比",
        "",
        "OpenCV CPU原生为动态K、FP64质心；适配时间包含固定C清零/拷贝及FP32转换。NPU端到端包含H2D、提交同步及完整输出D2H；纯kernel由msprof测量。跨设备时间比不称作融合加速比。",
        "",
        "| 场景 | 连通 | CPU线程 | OpenCV原生ms | OpenCV适配ms | NPU kernel ms | NPU端到端ms | 原生/端到端 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["algorithm"] == "DEFAULT":
            lines.append(
                f"|{r['case_id']}|{r['connectivity']}|{r['cpu_threads']}|{r['cpu_native_ms']:.4f}|{r['cpu_adapted_ms']:.4f}|{r['npu_kernel_ms']:.4f}|{r['npu_end_to_end_ms']:.4f}|{r['native_over_npu_e2e']:.3f}|"
            )
    (target / "external-comparison.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(npu_cases=len(gpu), external_configurations=len(rows))))


if __name__ == "__main__":
    main()
