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

set -euo pipefail

declare -A SOC_TO_ST_ARCH
SOC_TO_ST_ARCH=(["ascend910b"]="arch22" ["ascend950"]="arch35")

dotted_line="----------------------------------------------------------------"
print_msg() {
    local msg="$1"
    local date_time
    date_time=$(date +%Y-%m-%d/%H.%M.%S)
    echo "[INFO]${date_time}: ${msg}" >&2
}

print_error() {
    echo >&2
    echo "${dotted_line}" >&2
    local msg="$1"
    echo -e "\033[31m[ERROR] ${msg}\033[0m" >&2
    echo "${dotted_line}" >&2
    echo >&2
}

print_success() {
    echo >&2
    echo "${dotted_line}" >&2
    local msg="$1"
    echo -e "\033[32m[SUCCESS] ${msg}\033[0m" >&2
    echo "${dotted_line}" >&2
    echo >&2
}

print_warning() {
    echo >&2
    echo "${dotted_line}" >&2
    local msg="$1"
    echo -e "\033[33m[WARNING] ${msg}\033[0m" >&2
    echo "${dotted_line}" >&2
    echo >&2
}

get_op_categories() {
    local cmake_file="${framework_path}/cmake/variables.cmake"
    local categories=""

    if [[ -f "${cmake_file}" ]]; then
        categories=$(grep "OP_CATEGORY_LIST" "${cmake_file}" | \
            sed -n 's/set(OP_CATEGORY_LIST "\(.*\)")/\1/p' | \
            tr -d '"')
    else
        categories="image objdetect"
    fi

    categories="${categories} common"
    echo "${categories}"
}

extract_op_from_path() {
    local file_path="$1"
    local op_categories="$2"
    local op_name=""

    local rel_path="${file_path#${framework_path}/}"
    local parts=(${rel_path//\// })

    if [[ ${#parts[@]} -ge 2 ]]; then
        local first_dir="${parts[0]}"
        local second_dir="${parts[1]}"

        local is_category=0
        for cat in ${op_categories}; do
            if [[ "${first_dir}" == "${cat}" ]]; then
                is_category=1
                break
            fi
        done

        if [[ ${is_category} -eq 1 ]]; then
            if [[ "${second_dir}" == "common" ]]; then
                op_name="${first_dir}.common"
            else
                op_name="${second_dir}"
            fi
        elif [[ "${first_dir}" == "experimental" && ${#parts[@]} -ge 3 ]]; then
            local exp_type="${parts[1]}"
            local exp_name="${parts[2]}"
            for cat in ${op_categories}; do
                if [[ "${exp_type}" == "${cat}" ]]; then
                    if [[ "${exp_name}" == "common" ]]; then
                        op_name="${exp_type}.common"
                    else
                        op_name="${exp_name}"
                    fi
                    break
                fi
            done
        fi
    fi

    if [[ -n "${op_name}" ]]; then
        echo "${op_name}"
    fi
}

parse_ops_from_filelist() {
    local pr_filelist="$1"

    if [[ ! -f "${pr_filelist}" ]]; then
        print_error "pr_filelist not found: ${pr_filelist}"
        return 1
    fi

    local op_categories=$(get_op_categories)
    local changed_files=$(cat "${pr_filelist}" | grep -v '^$' | grep -v '^#' || echo "")

    if [[ -z "${changed_files}" ]]; then
        print_msg "No changed files in pr_filelist"
        return 0
    fi

    local ops_set=""
    while IFS= read -r file_line; do
        [[ -z "${file_line}" ]] && continue
        file_line=$(echo "${file_line}" | sed 's/^[MADRC]\t//')
        local op_name=$(extract_op_from_path "${file_line}" "${op_categories}")
        if [[ -n "${op_name}" ]]; then
            if [[ -z "${ops_set}" ]]; then
                ops_set="${op_name}"
            elif [[ ",${ops_set}," != *",${op_name},"* ]]; then
                ops_set="${ops_set},${op_name}"
            fi
        fi
    done <<< "${changed_files}"

    echo "${ops_set}"
}

merge_ops_lists() {
    local list1="$1"
    local list2="$2"
    local merged=""

    for op in ${list1//,/ }; do
        if [[ -z "${merged}" ]]; then
            merged="${op}"
        elif [[ ",${merged}," != *",${op},"* ]]; then
            merged="${merged},${op}"
        fi
    done

    for op in ${list2//,/ }; do
        if [[ -z "${merged}" ]]; then
            merged="${op}"
        elif [[ ",${merged}," != *",${op},"* ]]; then
            merged="${merged},${op}"
        fi
    done

    echo "${merged}"
}

usage() {
    echo "Usage: bash ops_st_test.sh [--soc_version=ascend950] [--ops=op1,op2,op3] [--test_type=kernel,aclnn,e2e] [--pr_filelist=pr_filelist.txt]"
    echo "       bash ops_st_test.sh pr_filelist.txt"
    echo "Options:"
    echo "    --soc_version   (Optional) Specify soc version. Supported: ascend910b, ascend950. If not specified, auto-detect via 'asys info -r=status'."
    echo "    --ops           (Optional) Specify operators to test (comma-separated). If not specified, extract from git diff."
    echo "    --test_type     (Optional) Specify test types to run (comma-separated). Supported: kernel, aclnn, e2e. Default: all types."
    echo "    --pr_filelist   (Optional) Path to file containing list of changed files (one per line). If not specified, extract from git diff."
    echo "    --case_path     (Optional) Custom base path for test cases. If specified, st_path will be {case_path}/${op_type}/${op_name}"
    echo "Examples:"
    echo "    bash ops_st_test.sh"
    echo "    bash ops_st_test.sh pr_filelist.txt"
    echo "    bash ops_st_test.sh --soc_version=ascend950"
    echo "    bash ops_st_test.sh --pr_filelist=pr_filelist.txt"
    echo "    bash ops_st_test.sh --soc_version=ascend910b --ops=resize_bilinear_v2,roi_align"
    echo "    bash ops_st_test.sh --soc_version=ascend950 --test_type=kernel"
    echo "    bash ops_st_test.sh --soc_version=ascend950 --test_type=kernel,e2e"
}

get_changed_ops() {
    local base_branch="master"
    local changed_files

    changed_files=$(git diff --name-only "${base_branch}...HEAD" 2>/dev/null || git diff --name-only HEAD~1 HEAD 2>/dev/null || echo "")

    if [[ -z "${changed_files}" ]]; then
        print_msg "No changed files detected"
        return 0
    fi

    local tmp_file="${build_path}/tmp/git_diff_filelist.txt"
    mkdir -p "${build_path}/tmp"
    echo "${changed_files}" > "${tmp_file}"
    local result=$(parse_ops_from_filelist "${tmp_file}")
    rm -f "${tmp_file}"

    if [[ -z "${result}" ]]; then
        print_msg "No ops detected from changed files"
        return 0
    fi

    echo "${result}"
}

download_ops_test_kit() {
    print_msg "Preparing build environment..."

    mkdir -p "${build_path}"

    if [[ ! -d "${ttk_path}" ]]; then
        print_msg "Downloading ops-test-kit via cmake..."
        print_msg "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"
        (cd "${build_path}" && cmake -DDOWNLOAD_OPS_TEST_KIT=ON -DASCEND_INSTALL_PATH="${ASCEND_HOME_PATH}" "${framework_path}") || {
            print_error "Failed to download ops-test-kit via cmake"
            exit 1
        }
        print_msg "ops-test-kit downloaded successfully"
    else
        print_msg "ops-test-kit already exists, skipping download"
    fi

    if [[ ! -d "${ttk_path}" ]]; then
        print_error "ttk_path does not exist after download"
        exit 1
    fi
}

find_op_code_path() {
    local op_name="$1"
    local code_path=$(find "${framework_path}" -type d -name "${op_name}" -not -path "*/build/*" -not -path "*/.git/*" -not -path "*/build_out/*" -not -path "*/third_party/*" -not -path "*/st/*" -not -path "*/examples/*" | head -1)

    if [[ -z "${code_path}" ]]; then
        return 1
    fi

    echo "${code_path}"
}

get_op_type() {
    local code_path="$1"
    local subdir_path=$(realpath "${code_path}")
    local op_type=$(basename "$(dirname "${subdir_path}")")
    echo "${op_type}"
}

find_test_cases() {
    local op_name="$1"
    local op_type="$2"
    local arch="$3"
    local test_case_files=()

    local st_path
    if [[ -n "${case_path}" ]]; then
        st_path="${case_path}/${op_type}/${op_name}"
    else
        st_path="${framework_path}/${op_type}/${op_name}/tests/st"
    fi

    if [[ ! -d "${st_path}" ]]; then
        [[ "${DEBUG_DEPENDENCIES:-}" == "TRUE" ]] && print_msg "No st test directory found for ${op_name} at ${st_path}"
        return 0
    fi

    local all_prefixes=("ttk_kernel" "ttk_aclnn" "ttk_e2e")
    local search_prefixes=()

    if [[ -n "${test_type_list}" ]]; then
        IFS=',' read -r -a input_types <<< "${test_type_list}"
        for input_type in "${input_types[@]}"; do
            # 兼容旧参数 pta，转换为 e2e
            if [[ "${input_type}" == "pta" ]]; then
                search_prefixes+=("ttk_e2e")
            else
                search_prefixes+=("ttk_${input_type}")
            fi
        done
    else
        search_prefixes=("${all_prefixes[@]}")
    fi

    # 第一步：查找通用用例（st/ttk_kernel_*.csv 等）
    for prefix in "${search_prefixes[@]}"; do
        local csv_files=$(find "${st_path}" -maxdepth 1 -name "${prefix}_*.csv" -type f ! -name "*_result.csv" 2>/dev/null)
        for csv_file in ${csv_files}; do
            local test_type="${prefix#ttk_}"
            test_case_files+=("${test_type}:${csv_file}")
        done
    done

    # 第二步：查找架构专用用例（st/arch35/ 或 st/arch22/）
    local arch_dirs=()
    if [[ -n "${arch}" ]]; then
        arch_dirs+=("${st_path}/${arch}")
    fi
    # --case_path 时用例目录由调用方提供，csv 本身不带 arch 字段，
    # 其下所有 archNN/ 子目录都是合法用例来源
    if [[ -n "${case_path}" ]]; then
        local d
        for d in "${st_path}"/arch[0-9]*; do
            [[ -d "${d}" ]] || continue
            [[ "${d}" == "${st_path}/${arch}" ]] && continue
            arch_dirs+=("${d}")
        done
    fi

    local arch_path
    for arch_path in "${arch_dirs[@]}"; do
        [[ -d "${arch_path}" ]] || continue
        if [[ -n "${arch}" && "$(basename "${arch_path}")" != "${arch}" ]]; then
            echo "[WARNING] ${op_name}: 用例目录 $(basename "${arch_path}") 与当前 arch ${arch} 不一致，按 --case_path 照常执行" >&2
        fi
        for prefix in "${search_prefixes[@]}"; do
            local csv_files=$(find "${arch_path}" -maxdepth 1 -name "${prefix}_*.csv" -type f ! -name "*_result.csv" 2>/dev/null)
            for csv_file in ${csv_files}; do
                local test_type="${prefix#ttk_}"
                test_case_files+=("${test_type}:${csv_file}")
            done
        done
    done

    echo "${test_case_files[*]}"
}

get_ops_test_path() {
    local op_name="$1"
    local op_type="$2"
    local ops_test_path="${framework_path}/${op_type}/${op_name}/tests"

    if [[ ! -d "${ops_test_path}" ]]; then
        print_msg "No tests directory found for ${op_name} at ${op_type}/${op_name}/tests"
        return 1
    fi

    echo "${ops_test_path}"
}

check_precision_status() {
    local result_csv="$1"
    local op_name="$2"
    local testcase_name="$3"

    if [[ ! -f "${result_csv}" ]]; then
        print_warning "Result csv file not found: ${result_csv}"
        return 1
    fi

    python3 "${framework_path}/scripts/ci/ops_test_util.py" \
        --action=check_precision \
        --result_csv="${result_csv}" \
        --op_name="${op_name}" \
        --testcase_name="${testcase_name}"

    return $?
}

check_plugin_assets() {
    local plugin_path="$1"
    local op_name="$2"

    local assets_path="${plugin_path}/assets"

    if [[ ! -d "${assets_path}" ]]; then
        print_warning "assets directory not found for ${op_name}: ${assets_path}"
        return 1
    fi

    local py_files=$(find "${assets_path}" -maxdepth 1 -name "*.py" -type f 2>/dev/null | head -1)
    if [[ -z "${py_files}" ]]; then
        print_warning "No .py files found in assets directory for ${op_name}: ${assets_path}"
        return 1
    fi

    return 0
}

run_kernel_test() {
    local op_name="$1"
    local test_csv="$2"
    local ops_test_path="$3"

    if [[ ! -f "${test_csv}" ]]; then
        print_warning "Test csv file not found: ${test_csv}, skipping this test case"
        return 0
    fi

    if [[ ! -d "${ops_test_path}" ]]; then
        print_warning "Plugin directory not found: ${ops_test_path}, skipping this test case"
        return 0
    fi

    if ! check_plugin_assets "${ops_test_path}" "${op_name}"; then
        return 0
    fi

    local testcase_name=$(basename "${test_csv}" .csv)
    if [[ "${test_csv}" == */arch3[0-9]/* || "${test_csv}" == */arch2[0-9]/* ]]; then
        testcase_name="$(basename "$(dirname "${test_csv}")")_${testcase_name}"
    fi
    local log_op_dir="${log_path}/${op_name}"
    mkdir -p "${log_op_dir}"

    print_msg "Running kernel test for ${op_name}, testcase: ${testcase_name}"

    cd "${ttk_path}"

    local cmd="python3 -m ttk kernel -i ${test_csv} -o ${log_op_dir}/${testcase_name}_result.csv --plugin ${ops_test_path} -c --pc=8 --warmup=false"
    print_msg "Executing: ${cmd}"

    local start_time=$(date +%s)
    set +e
    ${cmd} 2>&1 | tee "${log_op_dir}/${testcase_name}_run.log" > /dev/null
    local test_failed=${PIPESTATUS[0]}
    set -e
    local end_time=$(date +%s)
    local elapsed=$((end_time - start_time))

    if [[ ${test_failed} -ne 0 ]]; then
        print_error "kernel test failed for ${op_name}, testcase: ${testcase_name}, elapsed: ${elapsed}s"
    else
        print_msg "kernel test completed for ${op_name}, testcase: ${testcase_name}, elapsed: ${elapsed}s"
    fi

    local result_csv="${log_op_dir}/${testcase_name}_result.csv"
    echo "${result_csv}"

    if [[ ${test_failed} -ne 0 ]]; then
        return 1
    fi
}

run_aclnn_test() {
    local op_name="$1"
    local test_csv="$2"
    local ops_test_path="$3"

    local start_time=$(date +%s)
    print_warning "aclnn test not implemented yet for ${op_name}"
    # TODO: 待确定aclnn测试命令后实现
    local end_time=$(date +%s)
    local elapsed=$((end_time - start_time))
    print_msg "aclnn test elapsed: ${elapsed}s"
    return 0
}

run_e2e_test() {
    local op_name="$1"
    local test_csv="$2"
    local ops_test_path="$3"

    local start_time=$(date +%s)
    print_warning "e2e test not implemented yet for ${op_name}"
    # TODO: 待确定e2e测试命令后实现
    local end_time=$(date +%s)
    local elapsed=$((end_time - start_time))
    print_msg "e2e test elapsed: ${elapsed}s"
    return 0
}

summarize_op_results() {
    local op_name="$1"
    local test_type="$2"
    local result_csvs="$3"

    local summary_file="${log_path}/${test_type}_summary.csv"
    local summary_header="op_name,testcase_name,test_type,result_csv,status,precision"

    if [[ ! -f "${summary_file}" ]]; then
        echo "${summary_header}" > "${summary_file}"
    fi

    if [[ -z "${result_csvs}" ]]; then
        return 0
    fi

    for result_csv in ${result_csvs}; do
        if [[ ! -f "${result_csv}" ]]; then
            continue
        fi

        python3 "${framework_path}/scripts/ci/ops_test_util.py" \
            --action=summarize \
            --result_csv="${result_csv}" \
            --op_name="${op_name}" \
            --test_type="${test_type}" \
            --summary_file="${summary_file}"
    done
}

print_summary_table() {
    python3 "${framework_path}/scripts/ci/ops_test_util.py" \
        --action=print_table \
        --log_path="${log_path}"
}

# Run the arch-specific st_test.sh override for an op and print its result csv paths
run_override_st_test() {
    local op_name="$1"
    local st_test_sh="$2"
    local test_path="$3"

    local log_op_dir="${log_path}/${op_name}"
    mkdir -p "${log_op_dir}"

    # --test_type 过滤: 指定时按类型逐次调用(st_test.sh --exec_type 接单值), 未指定时整体跑一次
    local -a override_exec_types=("")
    if [[ -n "${test_type_list}" ]]; then
        IFS=',' read -r -a override_exec_types <<< "${test_type_list}"
    fi

    local start_time=$(date +%s)
    local test_failed=0
    local exec_type_args=()
    local exec_type_item
    set +e
    for exec_type_item in ${override_exec_types[@]+"${override_exec_types[@]}"}; do
        exec_type_args=()
        [[ -n "${exec_type_item}" ]] && exec_type_args=(--exec_type "${exec_type_item}")
        print_msg "Executing: bash ${st_test_sh} --test_path ${test_path} --ttk_path ${ttk_path} --output_path ${log_op_dir}${exec_type_item:+ --exec_type ${exec_type_item}}"
        bash "${st_test_sh}" --test_path "${test_path}" --ttk_path "${ttk_path}" \
            --output_path "${log_op_dir}" ${exec_type_args[@]+"${exec_type_args[@]}"} \
            2>&1 | tee -a "${log_op_dir}/st_test_run.log" > /dev/null
        [[ ${PIPESTATUS[0]} -ne 0 ]] && test_failed=1
    done
    set -e
    local end_time=$(date +%s)
    local elapsed=$((end_time - start_time))

    if [[ ${test_failed} -ne 0 ]]; then
        print_error "override st_test failed for ${op_name}, elapsed: ${elapsed}s"
    else
        print_msg "override st_test completed for ${op_name}, elapsed: ${elapsed}s"
    fi

    local result_csv
    for result_csv in "${log_op_dir}"/*_result.csv; do
        [[ -f "${result_csv}" ]] || continue
        echo "${result_csv}"
    done

    if [[ ${test_failed} -ne 0 ]]; then
        return 1
    fi
}

run_single_op_test() {
    local op_name="$1"

    print_msg "=== Testing op: ${op_name} ==="

    local code_path
    code_path=$(find_op_code_path "${op_name}") || true
    if [[ -z "${code_path}" ]]; then
        print_warning "Cannot find op directory for ${op_name}, skipping"
        return 0
    fi

    local op_type=$(get_op_type "${code_path}")
    print_msg "op_type: ${op_type}, op_name: ${op_name}"

    local arch="${SOC_TO_ST_ARCH[${soc_version}]:-}"
    if [[ -n "${arch}" ]]; then
        print_msg "soc_version: ${soc_version}, arch: ${arch}"
    fi

    local ops_test_path
    ops_test_path=$(get_ops_test_path "${op_name}" "${op_type}") || true
    if [[ -z "${ops_test_path}" ]]; then
        print_msg "No tests directory found, skipping ${op_name}"
        return 0
    fi

    # Override: run the arch-specific st_test.sh directly when present
    local override_st_test_sh=""
    local arch_path=""
    if [[ -n "${arch}" ]]; then
        arch_path="${framework_path}/${op_type}/${op_name}/tests/st/${arch}"
        if [[ -f "${arch_path}/st_test.sh" ]]; then
            override_st_test_sh="${arch_path}/st_test.sh"
        fi
    fi

    local result_csvs=()
    local kernel_csvs=()
    local aclnn_csvs=()
    local e2e_csvs=()
    local result_csv
    local testcase_name
    local op_error_flag=0

    if [[ -n "${override_st_test_sh}" ]]; then
        local override_ret=0
        local override_results
        override_results=$(run_override_st_test "${op_name}" "${override_st_test_sh}" "${arch_path}") || override_ret=1

        if [[ ${override_ret} -ne 0 ]]; then
            op_error_flag=1
        fi

        local result_basename
        while IFS= read -r result_csv; do
            [[ -z "${result_csv}" ]] && continue
            [[ -f "${result_csv}" ]] || continue
            result_csvs+=("${result_csv}")
            result_basename=$(basename "${result_csv}")
            if [[ "${result_basename}" == *kernel* ]]; then
                kernel_csvs+=("${result_csv}")
            elif [[ "${result_basename}" == *aclnn* ]]; then
                aclnn_csvs+=("${result_csv}")
            elif [[ "${result_basename}" == *e2e* ]]; then
                e2e_csvs+=("${result_csv}")
            else
                print_warning "Result csv name has no kernel/aclnn/e2e keyword, not summarized: ${result_basename}"
            fi
        done <<< "${override_results}"
    else
        local test_cases=$(find_test_cases "${op_name}" "${op_type}" "${arch}")

        if [[ -z "${test_cases}" ]]; then
            print_msg "No test cases found for ${op_name}"
            return 0
        fi

        local test_case_array=(${test_cases})

        for test_item in "${test_case_array[@]}"; do
            local test_type=$(echo "${test_item}" | cut -d':' -f1)
            local test_csv=$(echo "${test_item}" | cut -d':' -f2-)
            local test_ret=0

            case "${test_type}" in
                kernel)
                    result_csv=$(run_kernel_test "${op_name}" "${test_csv}" "${ops_test_path}") || test_ret=$?
                    if [[ ${test_ret} -ne 0 ]]; then
                        op_error_flag=1
                    fi
                    if [[ -n "${result_csv}" ]]; then
                        kernel_csvs+=("${result_csv}")
                    fi
                    ;;
                aclnn)
                    result_csv=$(run_aclnn_test "${op_name}" "${test_csv}" "${ops_test_path}") || test_ret=$?
                    if [[ ${test_ret} -ne 0 ]]; then
                        op_error_flag=1
                    fi
                    if [[ -n "${result_csv}" ]]; then
                        aclnn_csvs+=("${result_csv}")
                    fi
                    ;;
                e2e)
                    result_csv=$(run_e2e_test "${op_name}" "${test_csv}" "${ops_test_path}") || test_ret=$?
                    if [[ ${test_ret} -ne 0 ]]; then
                        op_error_flag=1
                    fi
                    if [[ -n "${result_csv}" ]]; then
                        e2e_csvs+=("${result_csv}")
                    fi
                    ;;
                *)
                    print_warning "Unknown test type: ${test_type}, skipping"
                    continue
                    ;;
            esac

            if [[ -n "${result_csv}" ]]; then
                result_csvs+=("${result_csv}")
            fi
        done
    fi

    summarize_op_results "${op_name}" "kernel" "${kernel_csvs[*]}"
    summarize_op_results "${op_name}" "aclnn" "${aclnn_csvs[*]}"
    summarize_op_results "${op_name}" "e2e" "${e2e_csvs[*]}"

    local arch="${SOC_TO_ST_ARCH[${soc_version}]:-}"
    if [[ -n "${arch}" ]]; then
        local merged_dir="${log_path}/${op_name}/${arch}"
        mkdir -p "${merged_dir}"

        local -A type_csvs_map=(
            ["kernel"]="${kernel_csvs[*]}"
            ["aclnn"]="${aclnn_csvs[*]}"
            ["e2e"]="${e2e_csvs[*]}"
        )

        for test_type_name in kernel aclnn e2e; do
            local type_csvs_str="${type_csvs_map[${test_type_name}]}"
            if [[ -z "${type_csvs_str}" ]]; then
                continue
            fi
            local -a type_csvs=(${type_csvs_str})
            if [[ ${#type_csvs[@]} -eq 0 ]]; then
                continue
            fi

            local merged_result="${merged_dir}/ttk_${test_type_name}_${op_name}_st_result.csv"
            local merged_log="${merged_dir}/ttk_${test_type_name}_${op_name}_st_run.log"

            local first_csv=1
            for csv in "${type_csvs[@]}"; do
                if [[ -f "${csv}" ]]; then
                    if [[ ${first_csv} -eq 1 ]]; then
                        awk 'NR == 1 { print; exit }' "${csv}" > "${merged_result}"
                        first_csv=0
                    fi
                    awk 'NR > 1' "${csv}" >> "${merged_result}"
                fi
            done

            : > "${merged_log}"
            for csv in "${type_csvs[@]}"; do
                local run_log="${csv%_result.csv}_run.log"
                if [[ -f "${run_log}" ]]; then
                    cat "${run_log}" >> "${merged_log}"
                    rm -f "${run_log}"
                fi
            done

            for csv in "${type_csvs[@]}"; do
                rm -f "${csv}"
            done

            echo "${op_name}:ttk_${test_type_name}_${op_name}_st:${merged_result}"
        done
    else
        for csv in "${result_csvs[@]}"; do
            testcase_name=$(basename "${csv}" _result.csv)
            echo "${op_name}:${testcase_name}:${csv}"
        done
    fi

    if [[ ${op_error_flag} -ne 0 ]]; then
        return 1
    fi
}

parse_args() {
    ops_list=""
    soc_version=""
    test_type_list=""
    pr_filelist=""
    case_path=""

    for arg in "$@"; do
        case "${arg}" in
            --ops=*)
                ops_list="${arg#*=}"
                ;;
            --soc_version=*)
                soc_version="${arg#*=}"
                ;;
            --test_type=*)
                test_type_list="${arg#*=}"
                ;;
            --pr_filelist=*)
                pr_filelist="${arg#*=}"
                ;;
            --case_path=*)
                case_path="${arg#*=}"
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            -*)
                print_error "Unknown argument: ${arg}"
                usage
                exit 1
                ;;
            *)
                if [[ -z "${pr_filelist}" ]]; then
                    pr_filelist="${arg}"
                else
                    print_error "Multiple pr_filelist arguments: ${pr_filelist} and ${arg}"
                    usage
                    exit 1
                fi
                ;;
        esac
    done

    if [[ -n "${pr_filelist}" && ! -f "${pr_filelist}" ]]; then
        print_error "pr_filelist not found: ${pr_filelist}"
        exit 1
    fi

    if [[ -n "${test_type_list}" ]]; then
        local unique_types=""
        IFS=',' read -r -a valid_types <<< "kernel,aclnn,e2e"
        IFS=',' read -r -a input_types <<< "${test_type_list}"
        for input_type in "${input_types[@]}"; do
            local found=0
            for valid_type in "${valid_types[@]}"; do
                if [[ "${input_type}" == "${valid_type}" ]]; then
                    found=1
                    break
                fi
            done
            if [[ ${found} -eq 0 ]]; then
                print_error "Unsupported test_type: ${input_type}. Supported: kernel, aclnn, e2e"
                exit 1
            fi
            if [[ ",${unique_types}," != *",${input_type},"* ]]; then
                unique_types+="${unique_types:+,}${input_type}"
            fi
        done
        test_type_list="${unique_types}"
    fi

    local chip_info=$(asys info -r=status 2>/dev/null || echo "")
    local detected_soc=""
    if echo "${chip_info}" | grep -q "Ascend 950"; then
        detected_soc="ascend950"
    elif echo "${chip_info}" | grep -q "Ascend 910"; then
        detected_soc="ascend910b"
    fi

    if [[ -z "${soc_version}" ]]; then
        if [[ -z "${detected_soc}" ]]; then
            print_error "Failed to detect SOC version via 'asys info -r=status'. Current environment does not support auto-detection. Please specify --soc_version manually."
            exit 1
        fi
        soc_version="${detected_soc}"
        print_msg "Auto-detected soc_version: ${soc_version}"
    else
        if [[ "${soc_version}" != "ascend910b" && "${soc_version}" != "ascend950" ]]; then
            print_error "Unsupported soc_version: ${soc_version}. Supported: ascend910b, ascend950"
            exit 1
        fi

        if [[ -n "${detected_soc}" && "${detected_soc}" != "${soc_version}" ]]; then
            print_error "SOC version mismatch: specified '${soc_version}' but detected '${detected_soc}' from 'asys info -r=status'"
            exit 1
        fi
    fi

    print_msg "soc_version: ${soc_version}"
    print_msg "ops_list: ${ops_list:-'auto detect from git diff or pr_filelist'}"
    print_msg "test_type_list: ${test_type_list:-'all types'}"
    if [[ -n "${pr_filelist}" ]]; then
        print_msg "pr_filelist: ${pr_filelist}"
    fi
    if [[ -n "${case_path}" ]]; then
        print_msg "case_path: ${case_path}"
    fi
}

framework_path="$(cd "$(dirname "$0")/../.." && pwd)"
build_path="${framework_path}/build"
log_path="${framework_path}/st/log"
ttk_path="${build_path}/third_party/ops-test-kit"

parse_args "$@"

rm -rf "${log_path:?}"/*
mkdir -p "${log_path}"

download_ops_test_kit

if [[ -n "${ops_list}" && -z "${pr_filelist}" ]]; then
    print_msg "Using ops from --ops parameter: ${ops_list}"
elif [[ -z "${ops_list}" && -n "${pr_filelist}" ]]; then
    print_msg "Extracting ops from pr_filelist..."
    print_msg "pr_filelist content:"
    cat "${pr_filelist}" | grep -v '^$' | grep -v '^#' | sed 's/^[MADRC]\t//' >&2
    ops_list=$(parse_ops_from_filelist "${pr_filelist}")
elif [[ -n "${ops_list}" && -n "${pr_filelist}" ]]; then
    print_msg "Merging ops from pr_filelist and --ops parameter..."
    print_msg "--ops input: ${ops_list}"
    print_msg "pr_filelist content:"
    cat "${pr_filelist}" | grep -v '^$' | grep -v '^#' | sed 's/^[MADRC]\t//' >&2
    ops_from_filelist=$(parse_ops_from_filelist "${pr_filelist}")
    ops_list=$(merge_ops_lists "${ops_from_filelist}" "${ops_list}")
else
    print_msg "Extracting ops from git diff..."
    ops_list=$(get_changed_ops)
fi

if [[ -z "${ops_list}" ]]; then
    print_msg "No ops to test"
    exit 0
fi

print_msg "Ops to test: ${ops_list}"

IFS=',' read -r -a op_name_array <<< "${ops_list}"

all_result_csvs=()
result_flag=0
for op_name in "${op_name_array[@]}"; do
    op_results=$(run_single_op_test "${op_name}") || result_flag=1
    if [[ -n "${op_results}" ]]; then
        while IFS= read -r line; do
            all_result_csvs+=("${line}")
        done <<< "${op_results}"
    fi
done

print_msg "=== Starting precision check for all test cases ==="
precision_flag=0
for result_info in "${all_result_csvs[@]}"; do
    op_name=$(echo "${result_info}" | cut -d':' -f1)
    testcase_name=$(echo "${result_info}" | cut -d':' -f2)
    result_csv=$(echo "${result_info}" | cut -d':' -f3)
    check_precision_status "${result_csv}" "${op_name}" "${testcase_name}" || precision_flag=1
done

print_summary_table

if [[ ${result_flag} -ne 0 ]]; then
    print_warning "Some tests failed, please check the log for details."
fi
if [[ ${precision_flag} -ne 0 ]]; then
    print_warning "Some precision checks failed, please check the details above."
fi
if [[ ${result_flag} -eq 0 && ${precision_flag} -eq 0 ]]; then
    print_success "All tests and precision checks passed."
fi
exit 0
