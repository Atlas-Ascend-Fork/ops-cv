# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the real launcher with tool doubles; never access CANN or an NPU."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


RECORD = """import json, os, sys
from pathlib import Path
with open(os.environ['CCSTATS_TEST_CALLS'], 'a') as stream:
    stream.write(json.dumps({'tool': Path(sys.argv[0]).name,
                             'visible': os.environ.get('ASCEND_RT_VISIBLE_DEVICES')}) + '\\n')
"""


class DeviceSelectionTest(unittest.TestCase):
    def invoke(self, visible, extra=None):
        launcher = Path(__file__).with_name("run_device.sh")
        with tempfile.TemporaryDirectory(prefix="ccstats-launcher-") as work:
            root = Path(work)
            binaries = root / "bin"
            binaries.mkdir()
            compiler = binaries / "g++"
            compiler.write_text(
                "#!/usr/bin/env python3\n"
                + RECORD
                + "output = Path(sys.argv[sys.argv.index('-o') + 1])\n"
                + f"output.write_text('#!/usr/bin/env python3\\n' + {RECORD!r})\n"
                + "output.chmod(0o700)\n"
            )
            compiler.chmod(0o700)
            python = binaries / "python"
            python.write_text("#!/usr/bin/env python3\n" + RECORD)
            python.chmod(0o700)
            calls_file = root / "calls.jsonl"
            env = os.environ.copy()
            env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
            env.pop("CCSTATS_PHYSICAL_DEVICE", None)
            env.update(
                PATH=str(binaries) + os.pathsep + env.get("PATH", ""),
                ASCEND_HOME_PATH=str(root / "unused-toolkit"),
                ASCEND_CUSTOM_OPP_PATH=str(root / "unused-vendor"),
                CCSTATS_TEST_CALLS=str(calls_file),
            )
            if visible is not None:
                env["ASCEND_RT_VISIBLE_DEVICES"] = visible
            if extra:
                env.update(extra)
            result = subprocess.run(
                ["bash", str(launcher), str(root / "output"), "--suite", "smoke"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            calls = (
                [json.loads(line) for line in calls_file.read_text().splitlines()]
                if calls_file.exists()
                else []
            )
            return result, calls

    def test_selected_device_reaches_all_children(self):
        for selected in ["0", "4", "7"]:
            with self.subTest(selected=selected):
                result, calls = self.invoke(selected)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    [call["tool"] for call in calls],
                    ["g++", "g++", "example", "python"],
                )
                self.assertEqual([call["visible"] for call in calls], [selected] * 4)

    def test_missing_or_invalid_selection_stops_before_tools(self):
        for selected in [None, "", "0,4", "-1", "+4", " 4", "four"]:
            with self.subTest(selected=selected):
                result, calls = self.invoke(selected)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(calls, [])

    def test_unrelated_task_setting_does_not_override_visible_device(self):
        result, calls = self.invoke("4", {"CCSTATS_PHYSICAL_DEVICE": "5"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 4)
        self.assertEqual([call["visible"] for call in calls], ["4"] * 4)


if __name__ == "__main__":
    unittest.main()
