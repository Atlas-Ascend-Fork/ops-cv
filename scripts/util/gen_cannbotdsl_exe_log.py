#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
把 cannbotdsl 的 kernel 编译耗时记录转成 exe_task 的日志格式。

驱动脚本在 <soc>/gen/<op>_cannbotdsl-<index>.txt 留有一行耗时记录，本脚本据此写
<soc>/bin/build_logs/<op>_cannbotdsl_<index>.log 并打印 --exe_time= 行，
供 scripts/ci 的 analyze_ops_time.py 和 op_compile_time_grouping.sh 统计。
"""

import argparse
import re
import time
from pathlib import Path

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
RECORD = re.compile(
    r"op_name \[(?P<op>[^\]]+)\].*?duration \[(?P<duration>[0-9.]+)\] "
    r"size \[\d+\] start_time \[(?P<start>[0-9.]+)\]"
)


def stamp(seconds):
    return time.strftime(TIME_FORMAT, time.localtime(seconds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soc-dir", type=Path, required=True, help="binary/<soc> 目录")
    parser.add_argument("--soc", required=True)
    parser.add_argument("--op", required=True)
    args = parser.parse_args()

    for record in sorted((args.soc_dir / "gen").glob(f"{args.op}_cannbotdsl-*.txt")):
        match = RECORD.search(record.read_text(encoding="utf-8"))
        if match is None:
            continue
        op = match["op"]
        start = float(match["start"])
        end = start + float(match["duration"])
        # 与 build_binary_op_exe_task.sh 一致：两个取整到秒的时间戳之差
        exe_time = int(end) - int(start)
        command = f"cannbotdsl --main_func={op} --soc_version={args.soc}"
        log = args.soc_dir / "bin" / "build_logs" / record.name.replace("-", "_")
        log = log.with_suffix(".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            f"[{stamp(start)}] Build started: {command}\n"
            f"[{stamp(end)}] exe_time: {exe_time} s\n",
            encoding="utf-8",
        )
        print(
            f"[INFO]exe_task: end to build kernel with cmd: {command} --exe_time={exe_time}",
            flush=True,
        )


if __name__ == "__main__":
    main()
