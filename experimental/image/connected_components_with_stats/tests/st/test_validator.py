# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Reject corrupted outputs; this test does not claim device validation."""

import unittest
import numpy as np
from run import golden, verify


class ValidatorTest(unittest.TestCase):
    def setUp(self):
        self.image = np.array([[2, 0, 255], [0, 1, 0], [3, 0, 4]], np.uint8)
        self.expected = golden(self.image, 4)
        n, labels, s, c = self.expected
        self.actual = [
            n,
            labels.astype(np.int32),
            s.astype(np.int32),
            c.astype(np.float32),
        ]

    def test_known_semantics(self):
        self.assertEqual(self.expected[0], 6)
        self.assertEqual(golden(self.image, 8)[0], 2)
        verify(self.image, self.actual, self.expected)

    def test_relabel_with_stats(self):
        n, labels, s, c = self.actual
        perm = np.array([0, 5, 4, 3, 2, 1])
        inverse = np.argsort(perm)
        verify(self.image, [n, perm[labels], s[inverse], c[inverse]], self.expected)

    def test_wrong_mapping_rejected(self):
        self.actual[2][1, 0] += 1
        with self.assertRaises(AssertionError):
            verify(self.image, self.actual, self.expected)

    def test_nan_rejected(self):
        self.actual[3][1, 0] = np.nan
        with self.assertRaises(AssertionError):
            verify(self.image, self.actual, self.expected)

    def test_split_merge_rejected(self):
        self.actual[1][0, 0] = 2
        with self.assertRaises(AssertionError):
            verify(self.image, self.actual, self.expected)

    def test_tail_rejected(self):
        self.actual[2] = np.vstack([self.actual[2], np.ones((1, 5), np.int32)])
        self.actual[3] = np.vstack([self.actual[3], np.zeros((1, 2), np.float32)])
        with self.assertRaises(AssertionError):
            verify(self.image, self.actual, self.expected)


class SuiteRegistryTest(unittest.TestCase):
    def test_registry_complete(self):
        from run import EXTRA_SUITES, load_extra

        self.assertEqual(set(EXTRA_SUITES), set(load_extra().GENERATORS))
        self.assertEqual(set(EXTRA_SUITES), set(load_extra().COUNTS))

    def test_unknown_suite_rejected(self):
        from run import cases

        with self.assertRaises(ValueError):
            list(cases("not-a-valid-suite"))


if __name__ == "__main__":
    unittest.main()
