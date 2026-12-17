#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Resolve each key independently so a partial SoC section can inherit from ALL.
get_kernel_option() {
  local config_dir="$1" soc="$2" op="$3" key="$4"
  local unit path value
  for unit in "$soc" ALL; do
    path="$config_dir/kernel-options-${unit}.ini"
    [[ -f "$path" ]] || continue
    value=$(read_kernel_ini_value "$path" "$op" "$key")
    if [[ -n "$value" ]]; then
      printf '%s\n' "$value"
      return
    fi
  done
}

read_kernel_ini_value() {
  awk -v section="[$2]" -v key="$3" '
    { sub(/\r$/, ""); sub(/^[[:space:]]+/, ""); sub(/[[:space:]]+$/, "") }
    /^\[/ { active = ($0 == section); next }
    active && index($0, "=") {
      name = substr($0, 1, index($0, "=") - 1)
      sub(/[[:space:]]+$/, "", name)
      if (name == key) {
        value = substr($0, index($0, "=") + 1)
        sub(/^[[:space:]]+/, "", value)
        print value
        exit
      }
    }
  ' "$1"
}
