#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Summarize raw device benchmark samples and match profiler tasks exactly."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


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


def read_rounds(paths):
    cases = {}
    expected_keys = None
    identity = None
    for path in paths:
        report = json.loads(Path(path).read_text())
        assert (
            report["executed"] == len(report["cases"]) > 0
            and report["failed"] == 0
            and report["skipped"] == 0
        )
        assert report["finalize_rc"] == 0
        current_identity = report_identity(report)
        assert (
            current_identity["vendor"]
            and current_identity["library_sha256"]
            and current_identity["loaded_libraries"]
        )
        if identity is None:
            identity = current_identity
        assert current_identity == identity, (
            "benchmark rounds refer to different packages or test sources"
        )
        round_keys = set()
        for c in report["cases"]:
            assert (
                c["status"] == "PASS"
                and len(c["event_ms"]) == len(c["end_to_end_ms"]) == 7
            )
            key = (c["id"], c["connectivity"])
            assert key not in round_keys
            round_keys.add(key)
            entry = cases.setdefault(
                key,
                dict(
                    id=c["id"],
                    connectivity=c["connectivity"],
                    shape=c["shape"],
                    count=c["count"],
                    sha=c["input_sha256"],
                    event=[],
                    wall=[],
                ),
            )
            assert entry["count"] == c["count"] and entry["shape"] == c["shape"]
            assert entry["sha"] == c["input_sha256"]
            entry["event"] += [x * 1000 for x in c["event_ms"][2:]]
            entry["wall"] += c["end_to_end_ms"][2:]
        if expected_keys is not None:
            assert round_keys == expected_keys
        expected_keys = round_keys
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", nargs="+", required=True)
    parser.add_argument("--candidate", nargs="+", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--profile-cases", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    devices = {
        json.loads(Path(path).read_text())["visible_device"]
        for path in args.baseline + args.candidate
    }
    assert (
        len(devices) == 1
        and next(iter(devices)).isascii()
        and next(iter(devices)).isdecimal()
    ), "comparison must use one physical device"
    baseline, candidate = read_rounds(args.baseline), read_rounds(args.candidate)
    assert baseline.keys() == candidate.keys()
    tasks = []
    for path in Path(args.profile).rglob("op_summary_*.csv"):
        with path.open(newline="") as f:
            tasks += [
                r
                for r in csv.DictReader(f)
                if r["OP Type"] == "ConnectedComponentsWithStats"
            ]
    tasks.sort(key=lambda r: float(r["Task Start Time(us)"]))
    prof = json.loads(Path(args.profile_cases).read_text())
    candidate_identity = report_identity(
        json.loads(Path(args.candidate[0]).read_text())
    )
    assert report_identity(prof) == candidate_identity, (
        "profiler and candidate refer to different packages or test sources"
    )
    expected_device = prof["visible_device"]
    assert expected_device in devices
    assert prof["executed"] == len(prof["cases"]) > 0
    assert prof["failed"] == prof["skipped"] == prof["finalize_rc"] == 0
    assert {(c["id"], c["connectivity"]) for c in prof["cases"]} == candidate.keys()
    # Every case: 7 timed invocations, then 1 fresh-allocation determinism check.
    assert len(tasks) == 8 * len(prof["cases"]), (len(tasks), len(prof["cases"]))
    kernel = {}
    for index, case in enumerate(prof["cases"]):
        measured = candidate[(case["id"], case["connectivity"])]
        assert case["status"] == "PASS" and len(case["event_ms"]) == 7
        assert (case["shape"], case["count"], case["input_sha256"]) == (
            measured["shape"],
            measured["count"],
            measured["sha"],
        )
        group = tasks[index * 8 : (index + 1) * 8]
        assert all(r["Device_id"] == expected_device for r in group)
        expected = ",".join(map(str, case["shape"]))
        assert all(r["Input Shapes"].strip('"') == expected for r in group)
        kernel[(case["id"], case["connectivity"])] = [
            float(r["Task Duration(us)"]) for r in group[2:7]
        ]
    rows = []
    for key, case in candidate.items():
        old = baseline[key]
        assert (
            old["count"] == case["count"]
            and old["shape"] == case["shape"]
            and old["sha"] == case["sha"]
        )
        rows.append(
            dict(
                case_id=key[0],
                connectivity=key[1],
                height=case["shape"][0],
                width=case["shape"][1],
                count=case["count"],
                samples=len(case["event"]),
                event_us=statistics.median(case["event"]),
                event_min_us=min(case["event"]),
                event_max_us=max(case["event"]),
                end_to_end_ms=statistics.median(case["wall"]),
                baseline_event_us=statistics.median(old["event"]),
                speedup=statistics.median(old["event"])
                / statistics.median(case["event"]),
                kernel_task_us=statistics.median(kernel[key]),
                kernel_min_us=min(kernel[key]),
                kernel_max_us=max(kernel[key]),
            )
        )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "performance.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        cases=len(rows),
        profiler_tasks=len(tasks),
        warmup_per_case=2,
        measured_per_round=5,
        rounds=len(args.candidate),
        metric="unprofiled event interval; speedup=baseline/candidate",
        geomean_speedup=math.exp(statistics.mean(math.log(r["speedup"]) for r in rows)),
        improved_over_5_percent=sum(r["speedup"] > 1.05 for r in rows),
        regressed_over_5_percent=sum(r["speedup"] < 1 / 1.05 for r in rows),
        measurement_identity=candidate_identity,
        visible_device=expected_device,
        rows=rows,
    )
    (output / "performance.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))


if __name__ == "__main__":
    main()
