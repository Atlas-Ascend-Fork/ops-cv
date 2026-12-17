# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[3]
HOST_CASES = {
    "op_host/test_sample_infershape.cpp",
    "op_host/test_sample_tiling.cpp",
    "op_host/arch35/test_sample_arch35_tiling.cpp",
}
API_CASES = {
    "op_api/test_aclnn_standard.cpp",
    "op_host/test_aclnn_flat.cpp",
    "op_host/op_api/test_aclnn_legacy.cpp",
}


@unittest.skipUnless(shutil.which("cmake"), "CMake is required")
class RootUtRegistrationTest(unittest.TestCase):
    def configure(self, selected="", host=True, api=True):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)

            def write(path, text=""):
                file = source / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(text, encoding="utf-8")

            write(
                "CMakeLists.txt",
                f"""cmake_minimum_required(VERSION 3.16)
project(root_ut_registration LANGUAGES CXX)
set(PKG_NAME test_cv)
set(ASCEND_COMPUTE_UNIT ascend950)
function(add_cann_third_party)
endfunction()
include("{REPO.as_posix()}/cmake/func.cmake")
include("{REPO.as_posix()}/cmake/ut.cmake")
function(add_opbase_modules)
endfunction()
function(add_tiling_sources)
endfunction()
function(get_npu_arch_by_soc_version soc result)
  set(${{result}} dav_3510 PARENT_SCOPE)
endfunction()
add_subdirectory(opt_in)
add_subdirectory(opt_out)
add_subdirectory(legacy/tests/ut/op_host)
""",
            )
            for op, option in (("opt_in", "AUTO_UT"), ("opt_out", "")):
                write(
                    f"{op}/CMakeLists.txt",
                    f"add_all_modules_sources({option} COMPUTE_UNIT dav_3510 TILING_DIR arch35)\n",
                )
                for case in (
                    HOST_CASES
                    | API_CASES
                    | {"op_host/arch22/test_wrong_arch_tiling.cpp"}
                ):
                    write(f"{op}/tests/ut/{case}")
            write(
                "legacy/tests/ut/op_host/CMakeLists.txt",
                """if(OP_HOST_UT)
  add_modules_ut_sources(UT_NAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
endif()
if(OP_API_UT)
  add_subdirectory(op_api)
endif()
""",
            )
            legacy_infer = "legacy/tests/ut/op_host/test_legacy_infershape.cpp"
            legacy_api = "legacy/tests/ut/op_host/op_api/test_aclnn_legacy.cpp"
            write(legacy_infer)
            write(legacy_api)
            write(
                "legacy/tests/ut/op_host/op_api/CMakeLists.txt",
                "add_modules_ut_sources(UT_NAME ${OP_API_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})\n",
            )
            build = source / "build"
            result = subprocess.run(
                [
                    "cmake",
                    "-S",
                    str(source),
                    "-B",
                    str(build),
                    "-G",
                    "Unix Makefiles",
                    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                    f"-DASCEND_OP_NAME={selected}",
                    f"-DOP_HOST_UT={int(host)}",
                    f"-DOP_API_UT={int(api)}",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            commands = build / "compile_commands.json"
            if not commands.exists():
                return []
            return sorted(
                str(Path(entry["file"]).relative_to(source))
                for entry in json.loads(commands.read_text(encoding="utf-8"))
            )

    def test_opt_in_and_legacy_selection(self):
        auto_cases = {f"opt_in/tests/ut/{case}" for case in HOST_CASES | API_CASES}
        legacy_cases = {
            "legacy/tests/ut/op_host/test_legacy_infershape.cpp",
            "legacy/tests/ut/op_host/op_api/test_aclnn_legacy.cpp",
        }
        self.assertEqual(self.configure(), sorted(auto_cases | legacy_cases))
        self.assertEqual(self.configure(selected="opt_in"), sorted(auto_cases))
        self.assertEqual(self.configure(selected="legacy"), sorted(legacy_cases))

    def test_collects_only_enabled_ut_types(self):
        self.assertEqual(
            self.configure("opt_in", api=False),
            sorted(f"opt_in/tests/ut/{case}" for case in HOST_CASES),
        )
        self.assertEqual(
            self.configure("opt_in", host=False),
            sorted(f"opt_in/tests/ut/{case}" for case in API_CASES),
        )
        self.assertEqual(self.configure("opt_in", host=False, api=False), [])
