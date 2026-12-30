#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# 在 CI 容器内上板执行 ATK 精度测试（ops-cv）。
#
# 与 ops-math 的差异:
#   - ops-cv 没有按算子拆分的 single 包, Pre_Compile 会把本次 PR 涉及的所有算子一起打成
#     一个自定义算子包 cann-ops-cv-custom_linux-aarch64.run, 因此这里只安装一次该包;
#   - 包内算子与 Pre_Compile 的生成逻辑保持一致: 用 scripts/ci/parse_changed_ops.py
#     从 pr_filelist.txt 解析出本次改动涉及的算子 (与 build.sh -f pr_filelist.txt 相同);
#   - 只收集 A2 可执行的 ATK 用例 (跳过 arch35 目录, 其为 A5 用例; arch22 用例保留)。
#
# 用法:
#   bash atk_run_test.sh <pkg_file> <test_result> [strict_mode]
#     pkg_file:    已落盘的 ops-cv 自定义算子包绝对路径 (cann-ops-cv-custom_linux-aarch64.run)
#     test_result: 结果目录, 存放 xlsx 报告与 result.txt
#     strict_mode: 用例失败是否阻断流水, 0=只告警(默认), 1=流水失败
#
# 环境要求:
#   - 镜像内已安装 atk(python wheel) 及依赖 pytz
#   - workspace 下存在 pr_filelist.txt (由 Download_Pr_Filelist 步骤下载)
#   - NPU 已透传, 卡数优先取 ASCEND_RT_VISIBLE_DEVICES, 未设置时用 npu-smi
set -eu

usage() {
  echo "Usage: bash atk_run_test.sh <pkg_file> <test_result> [strict_mode]" >&2
  exit 1
}

[ $# -ge 2 ] && [ $# -le 3 ] || usage

# ==============================
# 日志与安全工具
# ==============================
# CI 日志已带时间戳, 这里不再重复打印
log_info()  { echo "[INFO] $*"; }
log_warn()  { echo "[WARNING] $*"; }
log_error() { echo "[ERROR] $*" >&2; }

# 防误删: 目标为空、根目录或非绝对路径时拒绝执行
safe_rm_rf() {
  local target="$1"
  if [ -z "${target}" ] || [ "${target}" = "/" ] || [ "${target#/}" = "${target}" ]; then
    log_error "refuse to rm -rf '${target}'"
    exit 1
  fi
  rm -rf -- "${target}"
}

# 心跳: 用例执行期间每 60s 打一条日志, 防止 CI 判定无输出超时
heartbeat_pid=""

start_heartbeat() {
  touch "${TEST_RESULT}/heartbeat_flag"
  (
    sleep_pid=""
    trap 'if [ -n "${sleep_pid}" ]; then kill "${sleep_pid}" 2>/dev/null || true; fi; exit 0' TERM
    while [ -f "${TEST_RESULT}/heartbeat_flag" ]; do
      sleep 60 &
      sleep_pid=$!
      wait "${sleep_pid}" || exit 0
      sleep_pid=""
      if [ -f "${TEST_RESULT}/heartbeat_flag" ]; then
        log_info "Testing $1 is still running..."
      fi
    done
  ) &
  heartbeat_pid=$!
}

# 仅删标志文件不够: 下一例会重建同一路径, 仍在 sleep 的旧心跳醒来后会
# 继续用旧用例路径打印。必须回收子 shell。
stop_heartbeat() {
  safe_rm_rf "${TEST_RESULT}/heartbeat_flag"
  if [ -n "${heartbeat_pid}" ]; then
    kill "${heartbeat_pid}" 2>/dev/null || true
    wait "${heartbeat_pid}" 2>/dev/null || true
    heartbeat_pid=""
  fi
}

# ==============================
# 参数与常量
# ==============================
readonly SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# 脚本位于 <repo>/.gitcode/scripts/atk/, 上溯三级即仓库根目录
readonly REPO_PATH=$(cd "${SCRIPT_DIR}/../../.." && pwd)
readonly PKG_FILE=$1
readonly TEST_RESULT=$2
# 用例结果是否阻断流水: 0=只告警, 1=失败则脚本非 0 退出
# 两种模式都会跑完全部用例并输出汇总, 便于一次看全
readonly STRICT_MODE=${3:-0}
readonly TEST_CASE_ROOT=$(dirname "${TEST_RESULT}")/test_case
readonly PKG_DIR=$(dirname "${PKG_FILE}")
# 与 Pre_Compile 一致: pr_filelist.txt 落在仓库根目录(workspace)下
readonly PR_FILELIST="${REPO_PATH}/pr_filelist.txt"

if [ "${STRICT_MODE}" != "0" ] && [ "${STRICT_MODE}" != "1" ]; then
  log_error "strict_mode must be 0 or 1, got '${STRICT_MODE}'"
  exit 1
fi

readonly ASCEND_HOME="/usr/local/Ascend/ascend-toolkit"
# 本次运行的 ATK 工作目录: executor、atk_output、output_test 都放在这里
readonly ATK_WORK_DIR="${PKG_DIR}/atk_work"
readonly ATK_EXECUTOR_DIR="${ATK_WORK_DIR}/executor"
readonly PASS_PATTERN="|          0           | 100.0  |     Pass     |"

mkdir -p "${TEST_RESULT}"

trap 'stop_heartbeat' EXIT

log_info "repo_path:   ${REPO_PATH}"
log_info "pkg_file:    ${PKG_FILE}"
log_info "test_result: ${TEST_RESULT}"

# ATK 运行工作目录: executor 存放位置, 也是 atk 的相对路径基准
mkdir -p "${ATK_WORK_DIR}" "${ATK_EXECUTOR_DIR}"

# ==============================
# 运行环境
# ==============================
export ATK_BIND_CPU_TYPE=2
export PYTHONPATH=${ASCEND_HOME}/latest/python/site-packages:${ASCEND_HOME}/latest/opp/built-in/op_impl/ai_core/tbe:/home/siplib/lib
source ${ASCEND_HOME}/set_env.sh
export LD_LIBRARY_PATH=${ASCEND_HOME}/latest/tools/aml/lib64:${ASCEND_HOME}/latest/tools/aml/lib64/plugin:${ASCEND_HOME}/latest/lib64:${ASCEND_HOME}/latest/lib64/plugin/opskernel:${ASCEND_HOME}/latest/lib64/plugin/nnengine:${ASCEND_HOME}/latest/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64/driver:${ASCEND_HOME}/latest/opp/vendors/customize/op_api/lib:/home/siplib/lib:/usr/local/lib/python3.9/site-packages/torch/lib/:/usr/local/lib/python3.9/site-packages/torch_npu/lib/:/usr/local/lib:${LD_LIBRARY_PATH:-}
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1

# ==============================
# 设备: atk --devices 取的是可见设备列表的下标, 不是物理卡号
# npu-smi 显示的是物理卡号(容器内可能是 6/7 这类), 直接传给 atk 会报
#   device_id 6 is larger then real devices number: 2, all devices: [7, 6]
# 卡数优先取 ASCEND_RT_VISIBLE_DEVICES(平台注入; 需要指定卡时在 yaml 里设置即可)
# 未设置时退回 npu-smi; 2 张及以上用下标 0,1, 否则用 0
# ==============================
if [ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
  read -r -a VISIBLE_IDS <<< "${ASCEND_RT_VISIBLE_DEVICES//,/ }"
  DEVICE_ID="0"
  if [ ${#VISIBLE_IDS[@]} -ge 2 ]; then
    DEVICE_ID="0,1"
  fi
  log_info "ASCEND_RT_VISIBLE_DEVICES: ${ASCEND_RT_VISIBLE_DEVICES}, using DEVICE_ID: ${DEVICE_ID}"
else
  if ! command -v npu-smi >/dev/null 2>&1; then
    log_warn "npu-smi not found, machine unavailable, skip ATK test"
    exit 0
  fi
  mapfile -t NPU_IDS < <(npu-smi info 2>/dev/null \
    | awk '$2 ~ /^[0-9]+$/ && $5 == "OK" {print $2}' \
    | sort -un)
  if [ ${#NPU_IDS[@]} -eq 0 ]; then
    log_warn "no available NPU detected by npu-smi, skip ATK test"
    exit 0
  fi
  DEVICE_ID="0"
  if [ ${#NPU_IDS[@]} -ge 2 ]; then
    DEVICE_ID="0,1"
  fi
  log_info "npu ids: ${NPU_IDS[*]}, count: ${#NPU_IDS[@]}, using DEVICE_ID: ${DEVICE_ID}"
fi

if command -v npu-smi >/dev/null 2>&1; then
  log_info "npu-smi info (first 12 lines):"
  npu-smi info 2>&1 | sed -n '1,12p' || true
fi

# atk 及其依赖由镜像提供, 缺失时跳过上板测试
check_atk() {
  if ! command -v atk >/dev/null 2>&1; then
    log_warn "atk not found, skip ATK test"
    exit 0
  fi
  if ! python3 -c "import pytz" >/dev/null 2>&1; then
    log_warn "python3 module pytz not found, skip ATK test"
    exit 0
  fi
  log_info "atk path: $(command -v atk)"
}

# 安装本次自定义算子包(包含本次 PR 涉及的全部算子), 只安装一次
install_custom_pkg() {
  local vendors_dir="${ASCEND_HOME}/latest/opp/vendors"
  log_info "install custom pkg from ${PKG_FILE}"
  if [ -d "${vendors_dir}" ]; then
    rm -rf -- "${vendors_dir:?}"/*
  fi
  chmod +x "${PKG_FILE}"
  if ! bash "${PKG_FILE}" --force; then
    log_warn "install with --force failed, retry without args"
    bash "${PKG_FILE}"
  fi
  if [ ! -d "${vendors_dir}" ]; then
    log_error "vendor dir not found after install: ${vendors_dir}"
    return 1
  fi
  local dir
  dir=$(find "${vendors_dir}" -maxdepth 1 -mindepth 1 -type d -exec basename {} \; | head -n 1)
  if [ -z "${dir}" ]; then
    log_error "no vendor directory found in ${vendors_dir}"
    return 1
  fi
  export ASCEND_CUSTOM_OPP_PATH="${vendors_dir}/${dir}"
  local opapi_file
  opapi_file=$(find "${vendors_dir}/${dir}" -name "libcust_opapi.so" 2>/dev/null | head -n 1 || true)
  if [ -n "${opapi_file}" ]; then
    export ATK_CUSTOM_OPP_PATH="${opapi_file}"
    export LD_LIBRARY_PATH="$(dirname "${opapi_file}"):${LD_LIBRARY_PATH}"
  else
    log_warn "libcust_opapi.so not found under ${vendors_dir}/${dir}"
  fi
  log_info "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
  log_info "ATK_CUSTOM_OPP_PATH=${ATK_CUSTOM_OPP_PATH:-}"
  return 0
}

# 执行单个用例: 0=通过, 1=失败
run_one_case() {
  local testcase_file_path=$1 executor_file output status case_filename case_log rel_path operate_name
  local -a executor_opts=() atk_cmd

  # 上一个用例失败时可能未清理, 这里兜底, 避免 executor 串到当前用例
  rm -rf -- "${ATK_EXECUTOR_DIR:?}"/*
  [ -f "${testcase_file_path}" ] || { log_error "testcase file does not exist"; return 1; }

  shopt -s nullglob
  local -a executor_files=("$(dirname "${testcase_file_path}")"/executor_*)
  [ ${#executor_files[@]} -gt 0 ] && cp -f "${executor_files[@]}" "${ATK_EXECUTOR_DIR}/"
  safe_rm_rf "${ATK_WORK_DIR}/output_test"

  cd "${ATK_WORK_DIR}"
  executor_file=$(ls "${ATK_EXECUTOR_DIR}/" 2>/dev/null | grep 'executor_' | head -n 1 || true)
  [ -n "${executor_file}" ] && executor_opts=(-p "${ATK_EXECUTOR_DIR}/${executor_file}")

  log_info "Check JSON: ${testcase_file_path}"
  set +e
  output=$(python3 "${SCRIPT_DIR}/atk_check.py" --json-file "${testcase_file_path}" 2>&1)
  status=$?
  set -e
  if [ ${status} -ne 0 ]; then
    log_error "json check failed: ${output}"
    return 1
  fi
  log_info "Unique ID count: ${output}"

  case_filename=$(basename "${testcase_file_path}" | cut -d'.' -f1)
  case_log="${TEST_RESULT}/${case_filename}.log"
  rel_path=${testcase_file_path#"${TEST_CASE_ROOT}"/user_case/}
  operate_name=$(echo "${rel_path}" | cut -d'/' -f2)
  log_info "operate_name: ${operate_name}, device: ${DEVICE_ID}"

  atk_cmd=(atk node --backend pyaclnn --devices "${DEVICE_ID}" node --backend cpu task -c "${testcase_file_path}" "${executor_opts[@]}" --task accuracy)
  log_info "ATK cmd: ${atk_cmd[*]}"
  "${atk_cmd[@]}" 2>&1 | tee "${case_log}"

  log_info "Archiving results..."
  if [ -d "${ATK_WORK_DIR}/atk_output" ]; then
    cp -r "${ATK_WORK_DIR}"/atk_output/* "${TEST_RESULT}"
  else
    log_warn "atk_output directory does not exist. Skipping archiving."
  fi

  if grep -qF "${PASS_PATTERN}" "${case_log}"; then
    log_info "Test passed for ${testcase_file_path}."
  else
    log_error "Test failed for ${testcase_file_path}, log: ${case_log}"
    return 1
  fi

  chmod 770 -R "${TEST_RESULT}"
  rm -rf -- "${ATK_EXECUTOR_DIR:?}"/*
  return 0
}

# ==============================
# 解析包内算子(与 Pre_Compile 生成包时的算子识别逻辑一致)
# ==============================
log_info ">>>>>>>>>>>>>>>>>>>>>>> Resolve ops <<<<<<<<<<<<<<<<<<<<<<<<<<<"
OPS_RAW=""
if [ ! -f "${PR_FILELIST}" ]; then
  log_warn "pr_filelist.txt not found: ${PR_FILELIST}"
elif grep -q "scripts/ci/mirror_update_time.txt" "${PR_FILELIST}"; then
  # 更新镜像场景: 与 compile.sh 的 Pre_Compile 分支保持一致, 从 update_image.sh 获取算子列表
  OPS_RAW=$(bash "${REPO_PATH}/.gitcode/scripts/update_image.sh" "" 2>/dev/null | tail -n1 || true)
else
  # 复用 Pre_Compile / build.sh -f pr_filelist.txt 的算子识别逻辑
  if ! OPS_RAW=$(cd "${REPO_PATH}" && python3 scripts/ci/parse_changed_ops.py "${PR_FILELIST}" false); then
    log_warn "parse_changed_ops.py failed, treat as no ops"
    OPS_RAW=""
  fi
fi
mapfile -t OP_NAMES < <(printf '%s\n' "${OPS_RAW}" | tr ',;' '\n' \
  | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' | grep -v '^$')

if [ ${#OP_NAMES[@]} -eq 0 ]; then
  log_warn "no ops changed (only md/tests or no image/objdetect op), nothing to test"
  echo "pass" > "${TEST_RESULT}/result.txt"
  exit 0
fi
for op in "${OP_NAMES[@]}"; do
  log_info "related op: ${op}"
done

# ==============================
# 校验包
# ==============================
log_info ">>>>>>>>>>>>>>>>>>>>>>> Resolve package <<<<<<<<<<<<<<<<<<<<<<<<<<<"
if [ ! -f "${PKG_FILE}" ] || [ ! -s "${PKG_FILE}" ]; then
  log_warn "package not found or empty: ${PKG_FILE}, nothing to test"
  echo "pass" > "${TEST_RESULT}/result.txt"
  exit 0
fi
log_info "using package: ${PKG_FILE}, size: $(stat -c%s "${PKG_FILE}") bytes"

# ==============================
# 静态检查(在收集用例之前, 失败即退出, 避免后续浪费)
# ==============================
log_info ">>>>>>>>>>>>>>>>>>>>>>> Static check <<<<<<<<<<<<<<<<<<<<<<<<<<<"
if ! printf '%s\n' "${OP_NAMES[@]}" | python3 "${SCRIPT_DIR}/atk_check.py" -p "${REPO_PATH}" --ops -; then
  log_error "static check failed"
  exit 1
fi

# ==============================
# 拷贝 ST 用例
# ==============================
log_info ">>>>>>>>>>>>>>>>>>>>>>> Collect ST cases <<<<<<<<<<<<<<<<<<<<<<<<<<<"
readonly USER_CASE_ROOT="${TEST_CASE_ROOT}/user_case"
op_count=0
for op in "${OP_NAMES[@]}"; do
  dest=""
  for domain in $(ls -d "${REPO_PATH}"/*/ 2>/dev/null | xargs -I{} basename {}); do
    st_src="${REPO_PATH}/${domain}/${op}/tests/st"
    [ -d "${st_src}" ] || continue
    dest="${USER_CASE_ROOT}/${domain}/${op}"
    mkdir -p "${dest}"
    cp -r "${st_src}" "${dest}/st"
    log_info "copied: ${st_src} -> ${dest}/st"
    op_count=$((op_count + 1))
    break
  done
  if [ -z "${dest}" ]; then
    log_info "${op}: no ST dir found, skip"
  fi
done
log_info "collected ${op_count} operator dirs"

# A2 冒烟只执行 A2 可运行用例: 跳过 arch35(A5)目录
case_list=()
if [ -d "${TEST_CASE_ROOT}/user_case" ]; then
  mapfile -t case_list < <(find "${TEST_CASE_ROOT}/user_case" -type f -name "*.json" \
    | grep -v '/arch35/' | grep -Ev '/arch35_[^/]*\.json$' | sort)
fi

if [ ${#case_list[@]} -eq 0 ]; then
  log_warn "case_list is null"
  log_warn "No test cases to run. Exiting."
  echo "pass" > "${TEST_RESULT}/result.txt"
  exit 0
fi
for case in "${case_list[@]}"; do
  log_info "Generated case list: ${case}"
done

log_info ">>>>>>>>>>>>>>>>>>>>>>> Check ATK <<<<<<<<<<<<<<<<<<<<<<<<<<<"
check_atk

log_info ">>>>>>>>>>>>>>>>>>>>>>> Install package <<<<<<<<<<<<<<<<<<<<<<<<<<<"
if ! install_custom_pkg; then
  log_error "install custom package failed"
  exit 1
fi

log_info ">>>>>>>>>>>>>>>>>>>>>>> Start <<<<<<<<<<<<<<<<<<<<<<<<<<<"

# ==============================
# 逐个用例执行: 单个失败不中断, 结果汇总到最后
# ==============================
pass_count=0
fail_count=0
case_status_list=()
for case in "${case_list[@]}"; do
  log_info "current case is ${case}"
  start_heartbeat "${case}"
  status=0
  run_one_case "${case}" || status=$?
  stop_heartbeat
  rel_case=${case#"${TEST_CASE_ROOT}"/user_case/}
  if [ ${status} -eq 0 ]; then
    pass_count=$((pass_count + 1))
    case_status_list+=("PASS ${rel_case}")
  else
    fail_count=$((fail_count + 1))
    case_status_list+=("FAIL ${rel_case}")
  fi
  sleep 3
done

log_info ">>>>>>>>>>>>>>>>>>>>>>> Case summary <<<<<<<<<<<<<<<<<<<<<<<<<<<"
for item in "${case_status_list[@]}"; do
  log_info "${item}"
done
log_info "total: ${#case_status_list[@]}, pass: ${pass_count}, fail: ${fail_count}"

# ==============================
# 结果校验(xlsx 汇总)
# ==============================
log_info "Performing final verification of test results..."
xlsx_failed=0
if [ -d "${TEST_RESULT}" ]; then
  for result_file in "${TEST_RESULT}/"*_reports_*.xlsx; do
    if [ -f "${result_file}" ]; then
      log_info "Checking result file: ${result_file}"
      if ! status=$(python3 -c "import openpyxl; wb = openpyxl.load_workbook('${result_file}'); ws = wb['summary']; print(ws['D2'].value)" 2>&1); then
        log_warn "failed to read ${result_file}: ${status}"
        continue
      fi
      if [ "${status}" == "Failed" ]; then
        log_warn "xlsx summary indicates failure in ${result_file}"
        xlsx_failed=1
      fi
    else
      log_info "No result files found matching pattern."
      break
    fi
  done
else
  log_warn "Test result path does not exist. Skipping final verification."
fi

if [ ${fail_count} -gt 0 ] || [ ${xlsx_failed} -eq 1 ]; then
  if [ "${STRICT_MODE}" = "1" ]; then
    log_error "ATK test failed (fail: ${fail_count}, xlsx_failed: ${xlsx_failed})"
    exit 1
  fi
  log_warn "ATK test failed but strict_mode=0, keep the pipeline green (fail: ${fail_count}, xlsx_failed: ${xlsx_failed})"
fi
log_info "All tests completed."
echo "pass" > "${TEST_RESULT}/result.txt"
exit 0
