#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import torch

from atk.common.log import Logger
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.function_api import FunctionApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat

logging = Logger().get_logger()
try:
    import torch_npu  # noqa: F401  # 副作用导入: 完成torch的NPU后端注册, 不可被自动移除
except Exception:
    logging.warning("import torch_npu failed!!!")


@register("upsample_nearest3d")
class FunctionTorchUpsampleNearest3dApi(FunctionApi):
    def init_by_input_data(self, input_data: InputDataset):
        if self.device == "pyaclnn":
            del input_data.kwargs["mode"]
            del input_data.kwargs["antialias"]
            del input_data.kwargs["recompute_scale_factor"]
            del input_data.kwargs["format"]
            if "scale_factor" in input_data.kwargs and isinstance(
                input_data.kwargs["scale_factor"], tuple
            ):
                input_data.kwargs["scalesD_double"] = input_data.kwargs["scale_factor"][
                    0
                ]
                input_data.kwargs["scalesH_double"] = input_data.kwargs["scale_factor"][
                    1
                ]
                input_data.kwargs["scalesW_double"] = input_data.kwargs["scale_factor"][
                    2
                ]
                input_data.kwargs["outputSize"][0] = int(
                    input_data.kwargs["input"].shape[2]
                    * input_data.kwargs["scale_factor"][0]
                )
                input_data.kwargs["outputSize"][1] = int(
                    input_data.kwargs["input"].shape[3]
                    * input_data.kwargs["scale_factor"][1]
                )
                input_data.kwargs["outputSize"][2] = int(
                    input_data.kwargs["input"].shape[4]
                    * input_data.kwargs["scale_factor"][2]
                )
                del input_data.kwargs["scale_factor"]
            elif "scale_factor" in input_data.kwargs and not isinstance(
                input_data.kwargs["scale_factor"], tuple
            ):
                input_data.kwargs["scalesD_double"] = input_data.kwargs["scale_factor"]
                input_data.kwargs["scalesH_double"] = input_data.kwargs["scale_factor"]
                input_data.kwargs["scalesW_double"] = input_data.kwargs["scale_factor"]
                input_data.kwargs["outputSize"][0] = int(
                    input_data.kwargs["input"].shape[2]
                    * input_data.kwargs["scale_factor"]
                )
                input_data.kwargs["outputSize"][1] = int(
                    input_data.kwargs["input"].shape[3]
                    * input_data.kwargs["scale_factor"]
                )
                input_data.kwargs["outputSize"][2] = int(
                    input_data.kwargs["input"].shape[4]
                    * input_data.kwargs["scale_factor"]
                )
                del input_data.kwargs["scale_factor"]
            elif "size" in input_data.kwargs and isinstance(
                input_data.kwargs["size"], tuple
            ):
                input_data.kwargs["outputSize"][0] = input_data.kwargs["size"][0]
                input_data.kwargs["outputSize"][1] = input_data.kwargs["size"][1]
                input_data.kwargs["outputSize"][2] = input_data.kwargs["size"][2]
                input_data.kwargs["scalesD_double"] = 0
                input_data.kwargs["scalesH_double"] = 0
                input_data.kwargs["scalesW_double"] = 0
                del input_data.kwargs["size"]
            elif "size" in input_data.kwargs and not isinstance(
                input_data.kwargs["size"], tuple
            ):
                input_data.kwargs["outputSize"][0] = input_data.kwargs["size"][0]
                input_data.kwargs["outputSize"][1] = input_data.kwargs["size"][1]
                input_data.kwargs["outputSize"][2] = input_data.kwargs["size"][2]
                input_data.kwargs["scalesD_double"] = 0
                input_data.kwargs["scalesH_double"] = 0
                input_data.kwargs["scalesW_double"] = 0
                del input_data.kwargs["size"]
        else:
            del input_data.kwargs["scalesD_double"]
            del input_data.kwargs["scalesH_double"]
            del input_data.kwargs["scalesW_double"]
            del input_data.kwargs["outputSize"]
            del input_data.kwargs["format"]

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # 标杆正向计算
        output = None
        input_tensor = input_data.kwargs["input"]

        if input_tensor.shape == torch.Size([]) or (
            0 in input_tensor.shape
        ):  ##标量tensor和标量tensor场景
            output = input_tensor
        else:
            if not with_output:
                eval(self.api_name)(*input_data.args, **input_data.kwargs)
                return output
            self.change_flag = False
            if self.device == "cpu":
                args = self.change_data_dtype(
                    input_data.args, input_tensor.dtype, torch.float32
                )
                kwargs = self.change_data_dtype(
                    input_data.kwargs, input_tensor.dtype, torch.float32
                )
            else:
                args = input_data.args
                kwargs = input_data.kwargs

            if self.output is None:
                output = eval(self.api_name)(*args, **kwargs)
            else:
                eval(self.api_name)(*args, **kwargs)
                if isinstance(self.output, int):
                    output = args[self.output]
                elif isinstance(self.output, str):
                    output = kwargs[self.output]
                else:
                    raise ValueError(f"self.output {self.output} value is error")

            if self.change_flag:
                output = self.change_data_dtype(
                    output, torch.float32, input_tensor.dtype
                )
        return output

    def get_format(self, input_data: InputDataset, index=None, name=None):
        return AclFormat.ACL_FORMAT_ND
