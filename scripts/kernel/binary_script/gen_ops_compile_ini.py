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


def gen_ops_compile_ini(output_dir, simplified_keys, impl_modes, auto_syncs, options):
    configs = {}
    separator = "\x1f"
    for key, entries in (
        ("simplified_key", simplified_keys),
        ("impl_mode", impl_modes),
        ("auto_sync", auto_syncs),
        ("options", options),
    ):
        for entry in entries.split(separator):
            fields = entry.split(maxsplit=2)
            if len(fields) != 3:
                continue
            op, unit, value = fields
            value = value.strip()
            if key == "simplified_key" and value.lower() == "none":
                value = "None"
            configs.setdefault(unit, {}).setdefault(op, {})[key] = value

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = set()
    for unit, ops in configs.items():
        ini = output_dir / f"kernel-options-{unit}.ini"
        with ini.open("w", encoding="utf-8") as stream:
            for op, config in ops.items():
                stream.write(f"[{op}]\n")
                for key, value in config.items():
                    stream.write(f"{key}={value}\n")
                stream.write("\n")
        generated.add(ini)
    for stale in output_dir.glob("kernel-options-*.ini"):
        if stale not in generated:
            stale.unlink()


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print(
            "usage: gen_ops_compile_ini.py output_dir simplified_keys impl_modes auto_syncs options",
            file=sys.stderr,
        )
        sys.exit(2)
    gen_ops_compile_ini(*sys.argv[1:])
