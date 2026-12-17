#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
from pathlib import Path


def insert_ini_kernel_src(kernel_srcs, src_path, compute_unit):
    defaults, overrides = {}, {}
    for item in kernel_srcs.split(","):
        fields = item.split(maxsplit=2)
        if len(fields) != 3:
            continue
        op, unit, source = fields
        if unit == "ALL":
            defaults[op] = source
        elif unit == compute_unit:
            overrides[op] = source
    defaults.update(overrides)

    ini = Path(src_path) / f"aic-{compute_unit}-ops-info.ini"
    if not defaults or not ini.is_file():
        return

    original = ini.read_text(encoding="utf-8")
    lines = []
    source = None
    for line in original.splitlines(keepends=True):
        text = line.strip()
        if text.startswith("[") and text.endswith("]"):
            source = defaults.get(text[1:-1])
            lines.append(line)
            if source:
                if not line.endswith("\n"):
                    lines.append("\n")
                lines.append(f"kernelSrc.value={source}\n")
        elif not (source and text.startswith("kernelSrc.value=")):
            lines.append(line)
    updated = "".join(lines)
    if updated != original:
        ini.write_text(updated, encoding="utf-8")


if __name__ == "__main__" and len(sys.argv) >= 4:
    insert_ini_kernel_src(*sys.argv[1:4])
