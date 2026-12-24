#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import ast
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "parse_changed_files.py"
OPS_SCRIPT = SCRIPT.with_name("parse_changed_ops.py")


class KernelUtChangeSelectionTest(unittest.TestCase):
    def run_script(self, script, changed_paths, experimental=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in changed_paths:
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            changed = root / "changed.txt"
            changed.write_text("\n".join(changed_paths) + "\n", encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(script),
                    str(changed),
                    "TRUE" if experimental else "FALSE",
                ],
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout.strip()

    def run_parser(self, changed_paths, experimental=False):
        output = self.run_script(SCRIPT, changed_paths, experimental)
        related, _, soc = output.partition("&")
        return (set() if related == "set()" else ast.literal_eval(related)), soc

    def test_kernel_data_generator_and_comparator_trigger_kernel_ut(self):
        base = "image/col2_im_v2/tests/ut/op_kernel/col2_im_v2_data/"
        for filename in ("gen_data.py", "compare_data.py"):
            with self.subTest(filename=filename):
                selected, soc = self.run_parser([base + filename])
                self.assertEqual(selected, {"OP_KERNEL_UT"})
                self.assertEqual(soc, "")

    def test_framework_plugin_cases_trigger_host_tests(self):
        for directory in ("common", "image/sample", "objdetect/sample"):
            with self.subTest(directory=directory):
                selected, _ = self.run_parser(
                    [directory + "/tests/ut/framework/test_sample_onnx_plugin.cpp"]
                )
                self.assertEqual(selected, {"OP_HOST_UT"})
        selected, _ = self.run_parser(["common/tests/ut/framework/notes.cpp"])
        self.assertEqual(selected, set())

    def test_framework_selection_uses_plugin_name(self):
        for directory in ("common", "objdetect/roi_align", "experimental/image/sample"):
            with self.subTest(directory=directory):
                experimental = directory.startswith("experimental/")
                path = (
                    directory + "/tests/ut/framework/test_npu_roi_align_onnx_plugin.cpp"
                )
                selected, _ = self.run_parser([path], experimental)
                self.assertEqual(selected, {"OP_HOST_UT"})
                self.assertEqual(
                    self.run_script(OPS_SCRIPT, [path], experimental), "npu_roi_align"
                )

    def test_non_case_files_do_not_select_framework_plugins(self):
        for directory, fallback in (("common", ""), ("image/sample", "sample")):
            for filename in (
                "notes.cpp",
                "other_onnx_plugin.cpp",
                "test_other_onnx_plugin.h",
                "nested/test_other_onnx_plugin.cpp",
            ):
                with self.subTest(directory=directory, filename=filename):
                    path = directory + "/tests/ut/framework/" + filename
                    selected, _ = self.run_parser([path])
                    self.assertEqual(selected, set())
                    self.assertEqual(self.run_script(OPS_SCRIPT, [path]), fallback)

    def test_nested_directory_does_not_override_operator(self):
        path = "image/sample/sub/tests/ut/framework/test_other_onnx_plugin.cpp"
        selected, _ = self.run_parser([path])
        self.assertEqual(selected, set())
        self.assertEqual(self.run_script(OPS_SCRIPT, [path]), "sample")

    def test_kernel_cpp_still_triggers_kernel_ut(self):
        selected, _ = self.run_parser(
            ["image/col2_im_v2/tests/ut/op_kernel/test_col2_im_v2.cpp"]
        )
        self.assertEqual(selected, {"OP_KERNEL_UT"})

    def test_experimental_kernel_python_triggers_kernel_ut(self):
        path = "experimental/image/upsample_nearest3d/tests/ut/op_kernel/upsample_nearest3d_data/gen_data.py"
        selected, _ = self.run_parser([path], experimental=True)
        self.assertEqual(selected, {"OP_KERNEL_UT"})

    def test_unrelated_python_and_markdown_do_not_trigger_kernel_ut(self):
        selected, _ = self.run_parser(
            ["scripts/helper.py", "image/col2_im_v2/README.md"]
        )
        self.assertEqual(selected, set())


if __name__ == "__main__":
    unittest.main()
