#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""离线三方件一键下载脚本。

下载源与 SHA256 均对齐公共 cmake 仓（CANN_CMAKE_TAG=master-066）的在线口径：
  - 组件 tar 包统一使用 cann-3rd.obs 桶直链；
  - makeself 与 abseil-cpp 的 patch 是在线编译必选项，一并下载，并按 cmake 仓
    离线缓存目录布局存放（patch/makeself-2.5.0.patch、abseil-cpp/backport-CVE-2025-0838.patch），
    上传离线环境后可被 CANN_3RD_LIB_PATH 离线缓存逻辑直接复用；
  - 已存在且 SHA256 校验通过的文件跳过下载，校验失败或下载失败自动重试一次；
  - 任一 tar 包、patch 或 git 仓库失败时最终以非零退出码结束，且不影响其余项继续下载。
"""

import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request

# 与 cann-cmake master-066 third_party/*.cmake 的 REQ_URL / URL_HASH 保持一致
THIRD_FILES = [
    {
        "url": "https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/googletest/googletest-1.14.0.tar.gz",
        "sha256": "8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7",
    },
    {
        "url": "https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/json/json-3.12.0.tar.gz",
        "sha256": "4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187",
    },
    {
        "url": "https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/eigen/eigen-5.0.0.tar.gz",
        "sha256": "93f7f0462988b934e632a9fba58af55192ffceae38e8f46233f4f62cb1e79370",
    },
    {
        "url": "https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/protobuf/protobuf-25.1.tar.gz",
        "sha256": "9bd87b8280ef720d3240514f884e56a712f2218f0d693b48050c836028940a42",
    },
    {
        "url": "https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/abseil-cpp/abseil-cpp-20230802.1.tar.gz",
        "sha256": "987ce98f02eefbaf930d6e38ab16aa05737234d7afbab2d5c4ea7adbe50c28ed",
    },
    {
        "url": "https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/makeself/makeself-release-2.5.0.tar.gz",
        "sha256": "705d0376db9109a8ef1d4f3876c9997ee6bed454a23619e1dbc03d25033e46ea",
    },
    {
        "url": "https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/makeself/fix/makeself-2.5.0.patch",
        "sha256": "0ecac3fe200221353322626900d5257a59d98347f83653b98456e08475994486",
        "relpath": os.path.join("patch", "makeself-2.5.0.patch"),
    },
    {
        "url": "https://gitcode.com/cann-src-third-party/abseil-cpp/releases/download/20230802.1-h0/backport-CVE-2025-0838.patch",
        "sha256": "a4e4ef6fc4f4c1ed871a3472c5e650068aaadaad2adfef2c8ccb00918bb36d8c",
        "relpath": os.path.join("abseil-cpp", "backport-CVE-2025-0838.patch"),
    },
    {
        "url": "https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/cmake/cmake-master-066.tar.gz",
        "sha256": "dc3b4b2af23dfac66cf39760efc475181fc2d57844312d846c1dab5818c9e509",
    },
]

THIRD_GIT_REPOS = [
    "https://gitcode.com/cann/opbase.git",
]


def sha256_of(file_path):
    """计算文件 SHA256"""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_rel_path(entry):
    """获取文件相对下载目录的存放路径（patch 类文件按 cmake 仓离线缓存布局存放）"""
    relpath = entry.get("relpath")
    if relpath:
        return relpath
    return entry["url"].rstrip("/").split("/")[-1]


def download_once(url, temp_file_path):
    """下载到临时文件，失败时清理临时文件"""
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=300) as response:
        with open(temp_file_path, "wb") as f:
            shutil.copyfileobj(response, f)


def download_file(entry, current_dir):
    """下载单个文件并做 SHA256 完整性校验（校验失败自动重试一次）"""
    file_path = os.path.join(current_dir, file_rel_path(entry))
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    if os.path.exists(file_path):
        if sha256_of(file_path) == entry["sha256"]:
            print(f"已存在且校验通过，跳过: {file_path}")
            return True
        print(f"已存在但校验失败，重新下载: {file_path}")
        os.remove(file_path)

    temp_file_path = file_path + ".tmp"
    if os.path.exists(temp_file_path):
        os.remove(temp_file_path)

    print(f"正在下载 {entry['url']} 到 {file_path}")
    for attempt in (1, 2):
        try:
            download_once(entry["url"], temp_file_path)
            if sha256_of(temp_file_path) != entry["sha256"]:
                raise ValueError("SHA256 校验失败")
            os.rename(temp_file_path, file_path)
            print(f"下载成功: {file_path}")
            return True
        except Exception as e:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
            print(f"下载失败(第 {attempt} 次): {entry['url']}, {e}")
    return False


def clone_git_repo(git_cmd, url, repo_path):
    """克隆 Git 仓库"""
    try:
        subprocess.run([git_cmd, "clone", url, repo_path], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"克隆失败: {e}")
        return False


def update_git_repo(git_cmd, repo_path):
    """更新已存在的 Git 仓库"""
    git_dir = os.path.join(repo_path, ".git")
    if not os.path.isdir(git_dir):
        print(f"警告: {repo_path} 目录存在但不是 git 仓库，跳过更新。")
        return False

    print(f"目录 {repo_path} 已存在，执行 git pull 更新。")
    try:
        subprocess.run(
            [git_cmd, "-C", repo_path, "pull", "--ff-only"], check=True, timeout=600
        )
        print(f"更新成功: {repo_path}")
        return True
    except subprocess.TimeoutExpired:
        print(f"更新超时: {repo_path}")
        return False
    except subprocess.CalledProcessError as e:
        print(f"更新失败: {e}")
        return False


def ensure_git_repo(git_cmd, url, repo_path):
    """确保 git 仓库存在，如果不存在则克隆，如果存在则更新或重新克隆"""
    if not os.path.exists(repo_path):
        return clone_git_repo(git_cmd, url, repo_path)

    git_dir = os.path.join(repo_path, ".git")
    if os.path.isdir(git_dir):
        return update_git_repo(git_cmd, repo_path)
    print(f"警告: {repo_path} 不是 git 仓库，删除后重新克隆")
    shutil.rmtree(repo_path)
    return clone_git_repo(git_cmd, url, repo_path)


def get_repo_name(url):
    """从 Git URL 提取仓库名"""
    repo_name = url.rstrip("/").split("/")[-1]
    if repo_name.endswith(".git"):
        repo_name = repo_name[:-4]
    return repo_name


def main():
    """下载全部离线三方件，任一项失败时以非零退出码结束"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    failed = []
    for entry in THIRD_FILES:
        if not download_file(entry, current_dir):
            failed.append(entry["url"])

    git_cmd = shutil.which("git")
    if not git_cmd:
        print("警告: git 命令未找到，跳过 git 仓库下载，请安装 git 后重试。")
        failed.extend(THIRD_GIT_REPOS)
    else:
        for url in THIRD_GIT_REPOS:
            if not ensure_git_repo(
                git_cmd, url, os.path.join(current_dir, get_repo_name(url))
            ):
                failed.append(url)

    if failed:
        print("以下文件下载失败:")
        for url in failed:
            print(f"  {url}")
        sys.exit(1)
    print("全部三方件下载完成。")


if __name__ == "__main__":
    main()
