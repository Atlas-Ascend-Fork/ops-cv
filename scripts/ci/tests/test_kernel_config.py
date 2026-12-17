# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS / "util"))
from parse_ini_to_json import parse_ini_to_obj  # noqa: E402


class KernelConfigTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "build/tbe/config"
        self.cfg = self.config / "aic-ascend950-ops-info.ini"
        self.util = self.root / "scripts/util"
        self.binary = self.root / "scripts/kernel/binary_script"
        self.legacy = "scripts/kernel/binary_config"
        shutil.copytree(
            SCRIPTS / "util", self.util, ignore=shutil.ignore_patterns("__pycache__")
        )
        shutil.copytree(
            SCRIPTS / "kernel/binary_script",
            self.binary,
            ignore=shutil.ignore_patterns("__pycache__"),
        )

    def put(self, relative, content=""):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def run_command(self, *args, cwd=None, **environ):
        proc = subprocess.run(
            args,
            cwd=cwd,
            env={**os.environ, **environ},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return proc.stdout + proc.stderr

    def gen_options(self, simplified="", impl="", sync="", options=""):
        self.run_command(
            sys.executable,
            self.binary / "gen_ops_compile_ini.py",
            self.config,
            simplified,
            impl,
            sync,
            options,
        )

    def test_source_and_wrapper_options(self):
        self.put(
            self.cfg,
            "[ImageProjectiveTransform]\ninput0.name=x\ninput0.paramType=required\n"
            "opFile.value=image_projective_transform\n"
            "opInterface.value=image_projective_transform\n",
        )
        records = (
            "ImageProjectiveTransform ascend950 arch35/image_projective_transform,"
            "ImageProjectiveTransform ALL wrong,MissingOp ALL missing"
        )
        for _ in range(2):
            self.run_command(
                sys.executable,
                self.util / "insert_kernel_src.py",
                records,
                self.config,
                "ascend950",
            )
        self.assertEqual(self.cfg.read_text().count("kernelSrc.value="), 1)
        self.assertNotIn("wrong", self.cfg.read_text())
        info = {}
        parse_ini_to_obj(self.cfg, info)
        self.assertEqual(
            info["ImageProjectiveTransform"]["opFile"]["value"],
            "image_projective_transform",
        )
        self.assertNotIn("kernelSrc", info["ImageProjectiveTransform"])

        self.put(
            "build/tbe/ascendc/image_projective_transform/arch35/image_projective_transform.cpp"
        )
        self.put("build/tbe/dynamic/.keep")
        self.put("cmake/query.cmake", 'message("dav_3510")\n')
        self.put(
            f"{self.legacy}/ascendc_config.json",
            '[\n{"name": "ImageProjectiveTransform", "compute_units": ["dav_3510"], "auto_sync": false, '
            '"compile_options": {"dav_3510": ["--legacy-flag"]}}\n]\n',
        )
        self.gen_options(
            sync="ImageProjectiveTransform ascend950 false",
            options="ImageProjectiveTransform ALL --cce-prec-div=true,-mllvm -test",
        )
        wrapper_path = self.root / "build/tbe/dynamic/image_projective_transform.py"

        def generate_wrapper():
            wrapper_path.unlink(missing_ok=True)
            self.run_command(
                "bash",
                self.util / "gen_compile_option.sh",
                "ImageProjectiveTransform:ascend950",
                BUILD_BUILTIN_OPP="0",
            )
            return wrapper_path.read_text()

        wrapper = generate_wrapper()
        self.assertIn("arch35/image_projective_transform.cpp", wrapper)
        self.assertIn('"auto_sync": false', wrapper)
        self.assertIn('["--cce-prec-div=true", "-mllvm -test"]', wrapper)
        compile(wrapper, "image_projective_transform.py", "exec")
        self.assertNotIn("--legacy-flag", wrapper)

        self.gen_options(sync="ImageProjectiveTransform ascend950 true")
        wrapper = generate_wrapper()
        self.assertIn('"ascend950": ["--legacy-flag"]', wrapper)
        self.assertNotIn('"auto_sync": false', wrapper)

    def test_separator_safety_and_explicit_true(self):
        # 回归 1: 记录内可含路径（-I/opt/...），分隔符用 \x1f，不得截断选项值
        # 回归 2: 显式 auto_sync=true 落盘 ini 并覆盖 legacy ascendc_config.json 的 false
        self.put(
            self.cfg,
            "[Demo]\ninput0.name=x\ninput0.paramType=required\n"
            "opFile.value=demo\nopInterface.value=demo\n",
        )
        self.put(
            f"{self.legacy}/ascendc_config.json",
            '[{"name": "Demo", "compute_units": ["ascend950"], "auto_sync": false}]\n',
        )
        self.gen_options(
            sync="Demo ALL true\x1fOther ascend950 false",
            options="Demo ALL -I/opt/demo/include,-DTEST=1\x1fOther ALL --flag",
        )
        all_ini = (self.config / "kernel-options-ALL.ini").read_text()
        soc_ini = (self.config / "kernel-options-ascend950.ini").read_text()
        self.assertIn("auto_sync=true", all_ini)
        self.assertIn("options=-I/opt/demo/include,-DTEST=1", all_ini)
        self.assertIn("auto_sync=false", soc_ini)
        self.assertIn("options=--flag", all_ini)

        # 无 kernelSrc 时走 legacy 路径: ascendc/<op_file>/<op_file>.cpp
        self.put("build/tbe/ascendc/demo/demo.cpp")
        self.put("build/tbe/dynamic/.keep")
        wrapper_path = self.root / "build/tbe/dynamic/demo.py"
        wrapper_path.unlink(missing_ok=True)
        self.run_command(
            "bash",
            self.util / "gen_compile_option.sh",
            "Demo:ascend950",
            BUILD_BUILTIN_OPP="0",
        )
        wrapper = wrapper_path.read_text()
        self.assertNotIn('"auto_sync": false', wrapper)
        self.assertIn('["-I/opt/demo/include", "-DTEST=1"]', wrapper)
        compile(wrapper, "demo.py", "exec")

    def test_opc_options_and_legacy_fallback(self):
        self.put("build/tbe/temp/_ascend950_tmp.csv", "Demo,dynamic/demo_apt.py,demo\n")
        wrapper = self.put("build/tbe/dynamic/demo_apt.py")
        self.put(
            "image/demo/op_host/config/ascend950/demo_binary.json",
            '{"op_list": [{"bin_filename": "demo"}]}\n',
        )
        self.put(
            "image/demo/op_host/config/ascend950/demo_simplified_key.ini",
            "[Demo]\r\ndefault=2\r\n",
        )
        self.put(f"{self.legacy}/all_ops_impl_mode.ini", "Demo=high_precision\n")
        self.put(f"{self.legacy}/ascendc_config.json", "[]\n")
        task = self.put("tasks/.keep").parent

        def get_command():
            cmd = task / "opc_cmd.sh"
            if cmd.exists():
                cmd.unlink()
            log = self.run_command(
                "bash",
                "build_binary_opc_gen_task.sh",
                "Demo",
                "ascend950",
                self.root / "output",
                task,
                "OFF",
                "OFF",
                "OFF",
                "OFF",
                cwd=self.binary,
                HI_PYTHON=sys.executable,
            )
            self.assertTrue(cmd.is_file(), log)
            return cmd.read_text()

        self.gen_options("Demo ALL none", "Demo ascend950 high_performance,optional")
        cmd = get_command()
        self.assertIn(str(wrapper), cmd)
        self.assertIn("--impl_mode=high_performance,optional", cmd)
        self.assertNotIn("--simplified_key_mode", cmd)
        self.gen_options(sync="Demo ascend950 false")
        self.assertFalse((self.config / "kernel-options-ALL.ini").exists())
        cmd = get_command()
        self.assertIn(str(wrapper), cmd)
        self.assertIn("--impl_mode=high_precision ", cmd)
        self.assertIn("--simplified_key_mode=2", cmd)


if __name__ == "__main__":
    unittest.main()
