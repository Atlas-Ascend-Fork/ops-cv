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
set +e

REPOSITORY_NAME="ops-cv"

echo $(grep -E "^VERSION_ID=" /etc/os-release | cut -d'"' -f2)
export PATH=/opt/buildtools/python-3.10.2/bin:$PATH
if [[ "${task_name}" == *ubuntu24* ]]; then
    if sudo update-alternatives --set gcc /usr/bin/gcc-16 2>/dev/null; then
        echo "Switched to gcc-16"
    elif sudo update-alternatives --set gcc /usr/bin/gcc-15 2>/dev/null; then
        echo "Switched to gcc-15"
    elif sudo update-alternatives --set gcc /usr/bin/gcc-14 2>/dev/null; then
        echo "gcc-16/15 not available, fell back to gcc-14"
    fi
    export PATH=/opt/buildtools/python-3.10.2/bin:$PATH
else
    if [[ -f "/opt/rh/devtoolset-7/enable" ]]; then
        echo "source devtoolset"
        source /opt/rh/devtoolset-7/enable
    fi
    rm -rf /home/jenkins/opensource/lib_cache
    ln -s /home/jenkins/opensource/ubuntu20/lib_cache /home/jenkins/opensource/lib_cache
fi

if gcc --version | head -n1 | grep -q "15\."; then
    rm -rf /home/jenkins/opensource/lib_cache
    if [ -d /home/jenkins/opensource/gcc15 ]; then
        rm -rf /home/jenkins/opensource/gcc15/lib_cache/abseil-cpp
        rm -rf /home/jenkins/opensource/gcc15/lib_cache/device/abseil-cpp
        ln -s /home/jenkins/opensource/gcc15/lib_cache/ /home/jenkins/opensource/lib_cache
    elif [ -d /home/jenkins/opensource/gcc15x86 ]; then
        rm -rf /home/jenkins/opensource/gcc15x86/lib_cache/abseil-cpp
        rm -rf /home/jenkins/opensource/gcc15x86/lib_cache/device/abseil-cpp
        ln -s /home/jenkins/opensource/gcc15x86/lib_cache/ /home/jenkins/opensource/lib_cache
    fi
elif gcc --version | head -n1 | grep -q "14\."; then
    gcc --version
else
    gcc --version
    rm -rf /home/jenkins/opensource/lib_cache
    ln -s /home/jenkins/opensource/ubuntu20/lib_cache /home/jenkins/opensource/lib_cache
fi

if [ -z "${ASCEND_3RD_LIB_PATH}" ]; then
    export ASCEND_3RD_LIB_PATH=/home/jenkins/opensource
fi

if [ -f /home/jenkins/Ascend/cann/bin/setenv.bash ]; then
    source /home/jenkins/Ascend/cann/bin/setenv.bash
fi

LOG_HEAD()
{
    echo "========================================"
    echo "  $1"
    echo "========================================"
}

LOG_DO()
{
    echo "[LOG_DO] $*"
    "$@"
}

DP_ASSERT_EQUAL()
{
    local actual="$1"
    local expected="$2"
    local msg="$3"
    if [ "${actual}" != "${expected}" ]; then
        echo "::error::ASSERT FAILED: ${msg} (expected=${expected}, actual=${actual})"
        exit 1
    fi
}

LOG_HEAD "Build ${REPOSITORY_NAME}."
cd "${WORKSPACE}/" || exit

non_skip_count=$(grep -vE '(\.md$|^tests/)' "${WORKSPACE}/pr_filelist.txt" | grep -cv '^$')
if [ "${non_skip_count}" -eq 0 ]; then
    LOG_HEAD "pr_filelist.txt only contains .md or tests/ files, skip build"
    mkdir -p build_out
    touch build_out/skip_build.run
    touch single.tar.gz
    echo "api-check=continue" >> "${ATOMGIT_OUTPUT}"
    exit 0
fi
if [[ "${task_name}" =~ Compile_Ascend_X86_ubuntu24 ]]; then
    sed -i "1i set(CMAKE_EXPORT_COMPILE_COMMANDS ON)" "CMakeLists.txt"
    echo "api-check=compile" >> "${ATOMGIT_OUTPUT}"
else
    echo "api-check=continue" >> "${ATOMGIT_OUTPUT}"
fi

if [ "${task_name}" == "Pre_Compile" ]; then
    if grep -q "scripts/ci/mirror_update_time.txt" "${WORKSPACE}/pr_filelist.txt"; then
        ops_line=$(bash "${WORKSPACE}/update_image.sh" "$ops")
        ops=$(echo "$ops_line" | tail -n1)
        echo "ops: ${ops}"
    else
        ops=$(python3 "${WORKSPACE}/scripts/ci/parse_changed_ops.py" "${WORKSPACE}/pr_filelist.txt" false)
        echo "ops: ${ops}"
    fi
    echo "---------------------------------"
    echo "$ops"
    LOG_DO bash build.sh --pkg --ops="$ops" --cann_3rd_lib_path=${ASCEND_3RD_LIB_PATH}
    DP_ASSERT_EQUAL "$?" "0" "build ${ops}"
    ls build_out
    exit 0
fi

if [ "${task_name}" == "Check_Example" ]; then
    check_example_log=$(python3 scripts/ci/check_examples_ut.py "pr_filelist.txt" 2>&1) && check_example_ret=0 || check_example_ret=$?
    echo "${check_example_log}"
    if [ -f "build/check_examples_ut.csv" ] && [ "$(wc -l < "build/check_examples_ut.csv")" -gt 1 ]; then
        mkdir -p build_out
        cp -f "build/check_examples_ut.csv" "build_out/check_examples_ut.csv"
        echo "check_example_csv=1" >> "${ATOMGIT_OUTPUT}"
    fi
    if [ "${check_example_ret}" -ne 0 ]; then
        missing_ops=$(echo "${check_example_log}" | grep -oP '^check_example_failed=\K\S+' | paste -sd, -)
        echo "check_example_failed=${missing_ops}" >> "${ATOMGIT_OUTPUT}"
    fi
    DP_ASSERT_EQUAL "${check_example_ret}" 0 "check example ${task_name}"
    echo "exec cmd: [python3 scripts/ci/check_examples_ut.py pr_filelist.txt]"
    if [ ! -f "build_out/"*.run ]; then
        mkdir -p build_out
        touch build_out/cann-ops-cv-test_linux-aarch64.run
    fi
    exit 0
fi

if [ "${GE_ST_RT2}X" == "kirinx90X" ]; then
    if [ "${GIT_TARGET_BRANCH}" = "master" ]; then
        LOG_DO bash build.sh --pkg --soc=kirinx90 -f "pr_filelist.txt" --cann_3rd_lib_path=${ASCEND_3RD_LIB_PATH} -j16
        DP_ASSERT_EQUAL "$?" "0" "Build ${REPOSITORY_NAME}"
    else
        echo "not need build mobile_station"
        mkdir build_out
        touch build_out/cann-ops-cv-kirinx90_linux-x86_64.run
        exit 0
    fi
elif  [ "${GE_ST_RT2}X" == "kirinx9030X" ];then
    if [ "${GIT_TARGET_BRANCH}" = "master" ];then
        LOG_DO bash build.sh --pkg --soc=kirin9030 -f "pr_filelist.txt" --cann_3rd_lib_path=${ASCEND_3RD_LIB_PATH} -j16
        DP_ASSERT_EQUAL "$?" "0" "Build ${REPOSITORY_NAME}"
    else
        echo "not need build mobile_station"
        mkdir build_out
        touch build_out/cann-ops-cv-kirin9030_linux-x86_64.run
        exit 0
    fi
elif [ "${GE_ST_RT2}X" == "experimentalX" ]; then
    if [ "${GIT_TARGET_BRANCH}" = "master" ]; then
        LOG_DO bash build.sh --experimental --pkg -f "pr_filelist.txt" --cann_3rd_lib_path="/home/jenkins/opensource" -j16
        DP_ASSERT_EQUAL "$?" "0" "Build ${REPOSITORY_NAME}"
    else
        echo "not need build experimental"
        mkdir build_out
        touch build_out/cann-ops-cv-experimental_linux-${OS_TYPE}.run
        exit 0
    fi
elif [ "${GE_ST_RT2}X" == "A5X" ]; then
    if [ "${GIT_TARGET_BRANCH}" = "master" ]; then
        LOG_DO bash scripts/ci/compile_a5_pkg.sh "pr_filelist.txt" "-j16"
        DP_ASSERT_EQUAL "$?" "0" "Build ${REPOSITORY_NAME}"
        if [ ! -d "${WORKSPACE}/build_out" ]; then
            mkdir build_out
            touch build_out/cann-ops-cv-custom_linux-x86_64_950.run
        fi
        exit 0
    else
        echo "not need build A5"
        mkdir build_out
        touch build_out/cann-ops-cv-custom_linux-x86_64_950.run
        exit 0
    fi
elif [[ "${task_name}" =~ monitor ]]; then
    if [ "${GIT_TARGET_BRANCH}" = "master" ]; then
        if [[ "${task_name}" =~ "910c" ]]; then
            LOG_DO bash build.sh --pkg -f "${WORKSPACE}/pr_filelist.txt" --jit --cann_3rd_lib_path=${ASCEND_3RD_LIB_PATH} -j16 --soc=ascend910_93
            DP_ASSERT_EQUAL "$?" "0" "exec cmd: [bash build.sh --pkg -f ${WORKSPACE}/pr_filelist.txt --jit --soc=ascend910_93 -j16]"
        elif [[ "${task_name}" =~ "950" ]]; then
            LOG_DO bash build.sh --pkg -f "${WORKSPACE}/pr_filelist.txt" --jit --cann_3rd_lib_path=${ASCEND_3RD_LIB_PATH} -j16 --soc=ascend950
            DP_ASSERT_EQUAL "$?" "0" "exec cmd: [bash build.sh --pkg -f ${WORKSPACE}/pr_filelist.txt --jit --soc=ascend950 -j16]"
        else
            LOG_DO bash build.sh --pkg -f "${WORKSPACE}/pr_filelist.txt" --jit --cann_3rd_lib_path=${ASCEND_3RD_LIB_PATH} -j16 --soc=ascend910b
            DP_ASSERT_EQUAL "$?" "0" "exec cmd: [bash build.sh --pkg -f ${WORKSPACE}/pr_filelist.txt --jit --soc=ascend910b -j16]"
        fi
    else
        echo "not need build monitor"
        mkdir build_out
        touch build_out/cann-ops-cv_linux-x86_64.run
        exit 0
    fi
else
    if [ "${GIT_TARGET_BRANCH}x" == "masterx" ]; then
        LOG_DO bash build.sh --pkg --jit -f "${WORKSPACE}/pr_filelist.txt" --cann_3rd_lib_path=${ASCEND_3RD_LIB_PATH} -j16
    else
        LOG_DO bash build.sh --pkg --jit --cann_3rd_lib_path=${ASCEND_3RD_LIB_PATH} -j16
    fi
    DP_ASSERT_EQUAL "$?" "0" "Build ${REPOSITORY_NAME}"
fi


if [ ! -f "build_out/"*.run ]; then
    mkdir -p build_out
    touch build_out/cann-ops-cv-test_linux-aarch64.run
fi
