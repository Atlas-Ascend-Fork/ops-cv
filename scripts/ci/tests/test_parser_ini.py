# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
import tempfile
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS / "kernel" / "binary_script"))
from parser_ini import parse_ini_files, parse_ini_to_json  # noqa: E402


class ParserIniTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_ini(self, name, text):
        path = self.root / name
        path.write_text(text)
        return str(path)

    def test_missing_ini_raises_instead_of_empty_success(self):
        with self.assertRaises(FileNotFoundError):
            parse_ini_files([str(self.root / "missing.ini")])

    def test_empty_ini_fails_and_writes_no_json(self):
        ini = self.write_ini("empty.ini", "\n")
        out = self.root / "out.json"
        self.assertFalse(parse_ini_to_json([ini], str(out)))
        self.assertFalse(out.exists())

    def test_duplicate_op_section_raises(self):
        ini = self.write_ini(
            "dup.ini",
            "[OpA]\ninput0.name=first\ninput0.paramType=required\n"
            "[OpA]\ninput0.name=second\ninput0.paramType=required\n",
        )
        with self.assertRaises(RuntimeError):
            parse_ini_files([ini])

    def test_valid_ini_still_parses(self):
        ini = self.write_ini(
            "ok.ini", "[OpA]\ninput0.name=x\ninput0.paramType=required\n"
        )
        out = self.root / "out.json"
        self.assertTrue(parse_ini_to_json([ini], str(out)))
        self.assertIn('"OpA"', out.read_text())


if __name__ == "__main__":
    unittest.main()
