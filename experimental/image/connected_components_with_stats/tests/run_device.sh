#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail
: "${ASCEND_HOME_PATH:?activate the existing CANN environment}"
: "${ASCEND_CUSTOM_OPP_PATH:?select one private operator vendor directory}"
# The caller must explicitly select one device that they are authorized to use.
# The C++ runner also verifies the logical-to-physical mapping before launch.
[[ ${ASCEND_RT_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || { echo 'Select one authorized ASCEND_RT_VISIBLE_DEVICES index' >&2; exit 2; }
cc_output=${1:?output directory required}
shift
mkdir -p "$cc_output"
cc_output=$(cd "$cc_output" && pwd)
cc_operator=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
cc_flags=(-O2 -std=c++17 -Wall -Wextra -Werror
  -I "$ASCEND_HOME_PATH/include" -I "$ASCEND_CUSTOM_OPP_PATH/op_api/include"
  -L "$ASCEND_CUSTOM_OPP_PATH/op_api/lib" -L "$ASCEND_HOME_PATH/lib64"
  -lcust_opapi -lascendcl -lnnopbase
  "-Wl,-rpath,$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$ASCEND_HOME_PATH/lib64")
g++ "$cc_operator/examples/test_aclnn_connected_components_with_stats.cpp" "${cc_flags[@]}" -o "$cc_output/example"
g++ -fPIC -shared "$cc_operator/examples/test_aclnn_connected_components_with_stats.cpp" "${cc_flags[@]}" -o "$cc_output/libccstats_runner.so"
"$cc_output/example"
python "$cc_operator/tests/st/run.py" --library "$cc_output/libccstats_runner.so" --output "$cc_output/results.json" "$@"
