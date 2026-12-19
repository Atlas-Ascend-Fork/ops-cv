# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""YoloPreDetection 公开入口（YOLO v2/v3/v5 检测前置处理算子）。

入口契约（design/doc/Interface.md §输入、属性与输出）：
- x：(N, C, H, W) NCHW Tensor，float16/bfloat16/float32，C == boxes*(coords+1+classes)；
  非连续 x 在分配前显式物化为连续副本。
- 属性：boxes >= 1（默认 3）；coords == 4（默认 4）；classes ∈ [1, 1024]（默认 80）；
  yolo_version ∈ {V2, V3, V5}（默认 "V5"）；softmax/background 布尔（默认 False，仅 V2 生效）；
  softmaxtree 恒为 False（默认）。
- 输出（本入口 Host 独占分配，dtype/device 跟随 x，无别名）：coord_data (N, boxes*coords, H*W)、
  obj_prob (N, boxes*H*W)、classes_prob (N, classes, boxes*H*W)。
- 异常语义：TypeError（null_input / dtype_not_supported）、ValueError（shape_mismatch /
  attribute_value_out_of_range）；属性域校验先于通道对账。match_error 将上述异常映射到
  spec error_codes，供测试框架 CANNBOTDSL_ERROR_MATCHER 契约消费。

已交付：U02 MODE_1 B0 流式 σ 链；U03 MODE_2 端到端（B0 前缀 [0,5) sigmoid +
B1 组段 [5,5+classes) 类别组内 softmax）；U04 MODE_4 端到端（B0 前缀 [0,4) geo
sigmoid + B1 联合组段 [4,5+classes)：obj 与类别拼成一组先联合 softmax 再拆开分装，
f0g=4、G=1+classes、pass3 行映射 r=0→obj_prob、r≥1→classes_prob[(r−1)·boxes+a]，
组内和=1 含 obj）；U05 MODE_3 端到端（S=F 全流式、Gt=0；f=4 obj 直通：跳过 VF
与 out_ch，in 槽 UB→UB 原样供 CopyOut 无 cast 位保真，geo/cls 仍 sigmoid；V2 四
组合 8 属性组合路由至 MODE_1~4，V3/V5 忽略语义不变）。B1 数据通路为 U03 补证形态
（implement-u03 执行记录）：X tile 静态全量逻辑 (MAX_G+1,T_MAX)（P7 fallback，
MAX_G 已含 MODE_4 的 +1 组行）；CopyIn 全 dtype G 次 1D 行 mem_copy（P2 fallback）；
pass1/2/3 各自独立 @jit。
U07 导出契约：@export("yolo_pre_detection") 发布入口（无参同步函数）枚举
3 dtype × 3 bucket = 9 变体逐一构建（与运行入口共用 build_program，回调重新发起
编译请求不跳过已有产物）；Native 产物经 cannbotdsl.aot.build 收集发布、
register_directory 注册后加载执行（HostLaunch §6 导出义务）。

ops-cv 适配说明：本文件在保持原算子语义不变的前提下，兼容仓内
CANNBot-DSL 0.8.x（CANN 9.3.0）接口——Channel 迁移为 RingBuffer
(next_write/next_read)，Buffer 使用 make_layout 构造约定，Tensor.reinterpret
迁移为 cannbotdsl.from_tensor（并保留 0.7.x 回退路径）。
"""

from dataclasses import dataclass
import inspect

import torch

import cannbotdsl
from cannbotdsl import Constexpr
from cannbotdsl import dtypes
from cannbotdsl import make_layout
from cannbotdsl import host
from cannbotdsl import kernel
from cannbotdsl.aot import export
from cannbotdsl.buffer import Buffer
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    full_mask,
    mask_counter,
    update_mask,
    vadd,
    vadds,
    vcast,
    vdiv,
    vdups,
    vexp,
    vexp_sub,
    vload,
    vload_unpack,
    vmax,
    vmaxs,
    vmins,
    vneg,
    vstore,
    vstore_pack,
)
from cannbotdsl.ops.reg.cast import RoundingMode
from cannbotdsl.tensor import MemLoc

# 合法域取自 spec inputs.x.dtype_set 与 attributes machine_constraint（Interface §合法性）
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_YOLO_VERSIONS = ("V2", "V3", "V5")
_COORDS_FIXED = 4
_BOXES_MIN = 1
_CLASSES_MIN = 1
_CLASSES_MAX = 1024

# classes 分桶区间上界（TemplatePartition §配置维度：[1,128]→b1 / [129,256]→b2 / [257,1024]→b3）
_CLASSES_B1_UPPER = 128
_CLASSES_B2_UPPER = 256

# fp32 lane 数（LaunchData §配置及来源：256B/4B；σ 链掩码/展开步进单位）
VL32 = 64
# UB 可用容量（LaunchData §分桶与 UB 预算反解：get_mem_size("ub") 实测 253952B）
UB_AVAILABLE_BYTES = 253952
# vector 核数上限（HostLaunch §2：min(vector_core_num, 56)，soc-info 实测 56 AIV）
MAX_VECTOR_BLOCK_NUM = 56

_TORCH_TO_DSL = {
    torch.float16: dtypes.float16,
    torch.bfloat16: dtypes.bfloat16,
    torch.float32: dtypes.float32,
}


@dataclass(frozen=True)
class BucketConfig:
    """编译期分桶配置（max_g/t_max/t_stream 语义见 LaunchData §配置及来源）。"""

    name: str
    max_g: int
    t_max: int
    t_stream: int = 2048


# 桶参数数值取自 LaunchData §分桶表（b1:129/384，b2:257/192，b3:1025/48；t_stream=T_S=2048）
BUCKETS = (
    BucketConfig("b1", 129, 384),
    BucketConfig("b2", 257, 192),
    BucketConfig("b3", 1025, 48),
)


def select_bucket(classes: int) -> BucketConfig:
    """按 classes 查表返回编译分桶（b1/b2/b3，供 build_program 变体键消费）。"""
    if classes <= _CLASSES_B1_UPPER:
        return BUCKETS[0]
    if classes <= _CLASSES_B2_UPPER:
        return BUCKETS[1]
    return BUCKETS[2]


def estimate_ub(cfg: BucketConfig, elem_bytes: int) -> int:
    """单槽 UB 分区字节预算（LaunchData §分桶与 UB 预算反解的公式实例化）。"""
    x_bytes = (cfg.max_g + 1) * cfg.t_max * 4
    grp_out = (cfg.t_max + VL32) * elem_bytes
    m_s = 2 * (cfg.t_max + VL32) * 4
    stream = 4 * cfg.t_stream * elem_bytes
    return x_bytes + grp_out + m_s + stream


def _assert_ub_budget():
    """构建期断言：三桶 × 三 dtype 九组合预算全部 ≤ UB 可用容量（属性域内不可达失败）。"""
    elem_bytes = {torch.float16: 2, torch.bfloat16: 2, torch.float32: 4}
    for cfg in BUCKETS:
        for dtype in _SUPPORTED_DTYPES:
            required = estimate_ub(cfg, elem_bytes[dtype])
            if required > UB_AVAILABLE_BYTES:
                raise RuntimeError(
                    f"UB budget exceeded for bucket={cfg.name} dtype={dtype}: "
                    f"{required} > {UB_AVAILABLE_BYTES}"
                )


def _validate(
    x, boxes, coords, classes, yolo_version, softmax, background, softmaxtree
):
    if not isinstance(x, torch.Tensor):
        raise TypeError(
            f"x must be a torch.Tensor, got {type(x).__name__} (null_input)"
        )
    if x.ndim != 4 or any(dim < 1 for dim in x.shape):
        raise ValueError(
            f"x must be rank-4 NCHW with positive dims, got shape {tuple(x.shape)} (shape_mismatch)"
        )
    if x.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"x dtype must be one of float16/bfloat16/float32, got {x.dtype} (dtype_not_supported)"
        )
    if x.device.type != "npu":
        raise ValueError(
            f"x must be on an NPU device, got {x.device} (device not supported)"
        )
    if coords != _COORDS_FIXED:
        raise ValueError(
            f"coords must be {_COORDS_FIXED}, got {coords} (attribute_value_out_of_range)"
        )
    if boxes < _BOXES_MIN or not _CLASSES_MIN <= classes <= _CLASSES_MAX:
        raise ValueError(
            f"boxes must be >= {_BOXES_MIN} and classes must be in "
            f"[{_CLASSES_MIN}, {_CLASSES_MAX}], got boxes={boxes}, classes={classes} "
            "(attribute_value_out_of_range)"
        )
    if yolo_version not in _YOLO_VERSIONS or softmaxtree:
        raise ValueError(
            f"yolo_version must be one of {_YOLO_VERSIONS} and softmaxtree must be "
            f"False, got yolo_version={yolo_version!r}, softmaxtree={softmaxtree} "
            "(attribute_value_out_of_range)"
        )
    channel_count = x.shape[1]
    if channel_count != boxes * (coords + 1 + classes):
        raise ValueError(
            f"C={channel_count} != boxes*(coords+1+classes)="
            f"{boxes * (coords + 1 + classes)} (shape_mismatch)"
        )


def _derive_mode(yolo_version, softmax, background):
    if yolo_version in ("V3", "V5"):
        return 1
    if softmax and not background:
        return 2
    if background and not softmax:
        return 3
    if softmax and background:
        return 4
    return 1


_ERROR_CODE_TYPES = {
    "null_input": TypeError,
    "dtype_not_supported": TypeError,
    "shape_mismatch": ValueError,
    "attribute_value_out_of_range": ValueError,
}


def match_error(exc, code):
    """将入口异常映射到 spec error_code（CANNBOTDSL_ERROR_MATCHER 消费面）。"""
    expected_type = _ERROR_CODE_TYPES.get(code)
    if expected_type is None or not isinstance(exc, expected_type):
        return False
    return code in str(exc)


# 符号维度与参数绑定（LaunchData §参考示例：N 共享符号；HW 表达式；Co/Bo/K/Kb 独立 Dim）
_N_DIM = cannbotdsl.Dim("N", min=1)
_C_DIM = cannbotdsl.Dim("C", min=6)
_H_DIM = cannbotdsl.Dim("H", min=1)
_W_DIM = cannbotdsl.Dim("W", min=1)
_HW_EXPR = _H_DIM * _W_DIM
_CO_DIM = cannbotdsl.Dim("Co", min=4)
_BO_DIM = cannbotdsl.Dim("Bo", min=1)
_K_DIM = cannbotdsl.Dim("K", min=1)
_KB_DIM = cannbotdsl.Dim("Kb", min=1)


def make_specs(dtype):
    """按 LaunchData §阶段参数契约顺序构造四个 Tensor 规格描述。"""
    x_spec = cannbotdsl.TensorSpec((_N_DIM, _C_DIM, _H_DIM, _W_DIM), dtype)
    coord_spec = cannbotdsl.TensorSpec((_N_DIM, _CO_DIM, _HW_EXPR), dtype)
    obj_spec = cannbotdsl.TensorSpec((_N_DIM, _BO_DIM), dtype)
    cls_spec = cannbotdsl.TensorSpec((_N_DIM, _K_DIM, _KB_DIM), dtype)
    return x_spec, coord_spec, obj_spec, cls_spec


_RING_BUFFER_USES_LAYOUT = "layout" in inspect.signature(RingBuffer).parameters
_BUFFER_USES_LAYOUT = "layout" in inspect.signature(Buffer.__new__).parameters


def _buffer(location, shape, dtype):
    """Declare single-slot scratch using the installed Buffer constructor convention."""
    if _BUFFER_USES_LAYOUT:
        return Buffer(location, dtype, make_layout(shape))
    return Buffer(location, shape, dtype)


def _ring_buffer(location, shape, dtype, *, depth):
    """Declare typed ring slots across DSL 0.7/0.8 constructor conventions."""
    if _RING_BUFFER_USES_LAYOUT:
        return RingBuffer(location, dtype, make_layout(shape), depth=depth)
    return RingBuffer(location, shape, dtype, depth=depth)


_REINTERPRET = getattr(cannbotdsl, "reinterpret", None) or cannbotdsl.from_tensor
_REINTERPRET_USES_LAYOUT = "layout" in inspect.signature(_REINTERPRET).parameters


def _reinterpret(tensor, dtype=None, shape=None, offset=0):
    """Zero-copy storage view across DSL 0.7 (reinterpret) and 0.8 (from_tensor)."""
    if shape is not None and not isinstance(shape, (tuple, list)):
        shape = (shape,)
    if _REINTERPRET_USES_LAYOUT:
        layout = make_layout(shape) if shape is not None else None
        return _REINTERPRET(tensor, dtype=dtype, layout=layout, offset=offset)
    return _REINTERPRET(tensor, dtype=dtype, shape=shape, offset=offset)


@kernel
class YoloPreDetectionKernel:
    def __init__(self, cfg, dtype):
        self.cfg = cfg
        self.dtype = dtype
        self.is_16bit = dtype in (dtypes.float16, dtypes.bfloat16)
        self.in_ch = _ring_buffer(MemLoc.UB, (cfg.t_stream,), dtype, depth=2)
        self.out_ch = _ring_buffer(MemLoc.UB, (cfg.t_stream,), dtype, depth=2)
        # X tile 静态全量逻辑 (MAX_G+1, T_MAX)：capacity 背衬上超逻辑范围
        # reinterpret 被物理范围检查拒绝（U03 P7 补证），故逻辑即背衬
        self.x_tile = _ring_buffer(
            MemLoc.UB, (cfg.max_g + 1, cfg.t_max), dtypes.float32, depth=1
        )
        self.m_buf = _buffer(MemLoc.UB, (cfg.t_max + VL32,), dtypes.float32)
        self.s_buf = _buffer(MemLoc.UB, (cfg.t_max + VL32,), dtypes.float32)
        self.grp_out = _buffer(MemLoc.UB, (cfg.t_max + VL32,), dtype)

    def __call__(self, x, coord, obj, cls, boxes, classes, mode):
        block, blocks = get_block_idx(), get_block_num()
        n = x.shape[0]
        c = x.shape[1]
        h = x.shape[2]
        w = x.shape[3]
        hw = h * w
        f_total = 5 + classes
        s_fields = f_total
        if mode == 2:
            s_fields = 5
        elif mode == 4:
            s_fields = 4
        t_s = self.cfg.t_stream
        cs = (hw + t_s - 1) // t_s
        r_total = n * boxes * s_fields * cs
        cg = (hw + self.cfg.t_max - 1) // self.cfg.t_max
        group_total = 0
        if s_fields != f_total:
            group_total = n * boxes * cg
        x2 = x.view(n * c, hw)
        x4 = x.view(n * boxes, f_total, hw)
        coord2 = coord.view(n, boxes * 4, hw)
        obj3 = obj.view(n, boxes, hw)
        cls2 = cls.view(n, classes * boxes, hw)
        for t in range(block, r_total + group_total, blocks):
            if t < r_total:
                self._stream_task(
                    t, x2, coord2, obj3, cls2, c, hw, boxes, classes, s_fields, cs, mode
                )
            else:
                self._group_task(
                    t - r_total, x4, obj3, cls2, hw, boxes, classes, cg, mode
                )

    @jit
    def _stream_task(
        self, t, x2, coord2, obj3, cls2, c_total, hw, boxes, classes, s_fields, cs, mode
    ):
        t_s = self.cfg.t_stream
        ch = t % cs
        rr = t // cs
        rows_per_n = boxes * s_fields
        n_idx = rr // rows_per_n
        rem = rr % rows_per_n
        a_idx = rem // s_fields
        f_idx = rem % s_fields
        j0 = ch * t_s
        trt = min(t_s, hw - j0)
        src_row = n_idx * c_total + a_idx * (5 + classes) + f_idx
        src = x2[src_row, j0 : j0 + trt].view(trt)
        in_slot = self.in_ch.next_write()
        mem_copy(_reinterpret(in_slot, shape=trt), src)
        local = self.in_ch.next_read()
        # MODE_3 obj 直通（B0 §5.3 直通行；API §操作职责核对：显式设计决策）：
        # f=4 且 mode=3 跳过 VF（宽化/σ/收窄）与 out_ch（该任务 produce/consume
        # 计数为 0，B0 §5.5 槽协议不变），in 槽 UB→UB 原样供 CopyOut，无 cast 位保真
        out_view = _reinterpret(local, shape=trt)
        if mode != 3 or f_idx != 4:
            out_slot = self.out_ch.next_write()
            self._sigmoid_stream(local, out_slot, trt)
            out_read = self.out_ch.next_read()
            out_view = _reinterpret(out_read, shape=trt)
        # perm=[0,1,3,2]：输出坐标组序 x,y,h,w（Kernel §3 目标行公式）
        if f_idx < 4:
            g_idx = f_idx if f_idx < 2 else 5 - f_idx
            dst = coord2[n_idx, g_idx * boxes + a_idx, j0 : j0 + trt].view(trt)
            mem_copy(dst, out_view)
        elif f_idx == 4:
            dst = obj3[n_idx, a_idx, j0 : j0 + trt].view(trt)
            mem_copy(dst, out_view)
        else:
            dst = cls2[n_idx, (f_idx - 5) * boxes + a_idx, j0 : j0 + trt].view(trt)
            mem_copy(dst, out_view)

    @jit
    def _sigmoid_stream(self, in_slot, out_slot, trt):
        # MODE_1 σ 链（DESIGN-BRANCH-B0 §5.3，R2 修正和式；结合序 t1+(t2-0.5)；
        # NaN 传播与 16bit 宽化/收窄组合均已设备补证）
        padded = (trt + VL32 - 1) // VL32 * VL32
        with vf(mode="simd"):
            full = full_mask()
            one = vdups(1.0, dtypes.float32, mask=full)
            counter = mask_counter(trt)
            for off in range(0, padded, VL32):
                mask, counter = update_mask(counter, elem_bits=32)
                if const_expr(self.is_16bit):
                    xu = vload_unpack(in_slot, off, unpack_mode=UnpackMode.B16_TO_B32)
                    v = vcast(xu, dtypes.float32, mask=full)
                else:
                    v = vload(in_slot, off)
                a = vmins(v, 0.0, mask=full)
                b = vmaxs(v, 0.0, mask=full)
                e1 = vexp(a, mask=full)
                e2 = vexp(vneg(b, mask=full), mask=full)
                t1 = vdiv(e1, vadds(e1, 1.0, mask=full), mask=full)
                t2 = vdiv(one, vadds(e2, 1.0, mask=full), mask=full)
                r = vadd(t1, vadds(t2, -0.5, mask=full), mask=full)
                if const_expr(self.is_16bit):
                    vstore_pack(
                        out_slot,
                        off,
                        vcast(r, self.dtype, mask=full, rounding=RoundingMode.RN),
                        mask,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                else:
                    vstore(out_slot, off, r, mask)

    @jit
    def _group_task(self, t_prime, x4, obj3, cls2, hw, boxes, classes, cg, mode):
        # B1 组任务（Kernel §3 组任务公式）：M2 组=cls 段 [5,F)（G=classes）；
        # M4 联合组=obj+cls 段 [4,F)（G=1+classes，先联合计算再拆开分装）；
        # CopyIn 为 P2 fallback 逐行形态——见 implement-u03 执行记录 §3
        t_max = self.cfg.t_max
        qq = t_prime // cg
        ch = t_prime % cg
        n = qq // boxes
        a = qq % boxes
        j0 = ch * t_max
        trt = min(t_max, hw - j0)
        g = classes
        f0g = 5
        if mode == 4:
            g = 1 + classes
            f0g = 4
        na = n * boxes + a
        slot = self.x_tile.next_write()
        for r in range(g):
            src_row = x4[na, f0g + r, j0 : j0 + trt].view(trt)
            if const_expr(self.is_16bit):
                x16 = _reinterpret(
                    slot,
                    dtype=self.dtype,
                    shape=(2 * (self.cfg.max_g + 1) * t_max,),
                )
                mem_copy(_reinterpret(x16, shape=trt, offset=r * t_max * 4), src_row)
            else:
                mem_copy(_reinterpret(slot, shape=trt, offset=r * t_max * 4), src_row)
        self._group_pass1(slot, g, trt)
        self._group_pass2(slot, g, trt)
        self._group_pass3(slot, obj3, cls2, n, a, boxes, g, trt, j0, mode)
        self.x_tile.next_read()

    @jit
    def _group_pass1(self, slot, g, trt):
        # pass1：m←首行；m=vmax(m, x_r) r=1..G-1；vstore m_buf（NaN 随 vmax 传播）。
        # X 行读取以平铺视图+线性偏移承载（B1 §5.2 切片等价物）：末行 64-lane
        # 越读落 (MAX_G+1)·T_MAX 背衬界内（Kernel §3 访问界证明）
        padded = (trt + VL32 - 1) // VL32 * VL32
        if const_expr(self.is_16bit):
            x_read = _reinterpret(
                slot,
                dtype=self.dtype,
                shape=(2 * (self.cfg.max_g + 1) * self.cfg.t_max,),
            )
        else:
            x_read = _reinterpret(slot, shape=((self.cfg.max_g + 1) * self.cfg.t_max,))
        with vf(mode="simd"):
            full = full_mask()
            counter = mask_counter(trt)
            for off in range(0, padded, VL32):
                mask, counter = update_mask(counter, elem_bits=32)
                if const_expr(self.is_16bit):
                    m = vcast(
                        vload_unpack(x_read, off, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                else:
                    m = vload(x_read, off)
                for r in range(1, g):
                    if const_expr(self.is_16bit):
                        x_r = vcast(
                            vload_unpack(
                                x_read,
                                r * 2 * self.cfg.t_max + off,
                                unpack_mode=UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                    else:
                        x_r = vload(x_read, r * self.cfg.t_max + off)
                    m = vmax(m, x_r, mask=full)
                vstore(self.m_buf, off, m, full)

    @jit
    def _group_pass2(self, slot, g, trt):
        # pass2：s←0；s=vadd(s, vexp_sub(x_r, m)) r 升序（fp32 顺序累加）；vstore s_buf
        padded = (trt + VL32 - 1) // VL32 * VL32
        if const_expr(self.is_16bit):
            x_read = _reinterpret(
                slot,
                dtype=self.dtype,
                shape=(2 * (self.cfg.max_g + 1) * self.cfg.t_max,),
            )
        else:
            x_read = _reinterpret(slot, shape=((self.cfg.max_g + 1) * self.cfg.t_max,))
        with vf(mode="simd"):
            full = full_mask()
            counter = mask_counter(trt)
            for off in range(0, padded, VL32):
                mask, counter = update_mask(counter, elem_bits=32)
                m = vload(self.m_buf, off)
                s = vdups(0.0, dtypes.float32, mask=full)
                for r in range(0, g):
                    if const_expr(self.is_16bit):
                        x_r = vcast(
                            vload_unpack(
                                x_read,
                                r * 2 * self.cfg.t_max + off,
                                unpack_mode=UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                    else:
                        x_r = vload(x_read, r * self.cfg.t_max + off)
                    s = vadd(s, vexp_sub(x_r, m, mask=full), mask=full)
                vstore(self.s_buf, off, s, full)

    @jit
    def _group_pass3(self, slot, obj3, cls2, n, a, boxes, g, trt, j0, mode):
        # pass3：逐行 vexp_sub→vdiv(s)→收窄 vstore(grp_out)→mem_copy 目标行
        # （M2 行映射 r→cls2[n, r·boxes+a]；M4 拆装映射 r=0→obj3[n,a]、
        # r≥1→cls2[n,(r−1)·boxes+a]（B1 §5.3，VF 外标量分支）；
        # s=0 时 0/0=NaN 为 spec all_neg_inf 语义）
        padded = (trt + VL32 - 1) // VL32 * VL32
        if const_expr(self.is_16bit):
            x_read = _reinterpret(
                slot,
                dtype=self.dtype,
                shape=(2 * (self.cfg.max_g + 1) * self.cfg.t_max,),
            )
        else:
            x_read = _reinterpret(slot, shape=((self.cfg.max_g + 1) * self.cfg.t_max,))
        for r in range(0, g):
            with vf(mode="simd"):
                full = full_mask()
                counter = mask_counter(trt)
                for off in range(0, padded, VL32):
                    mask, counter = update_mask(counter, elem_bits=32)
                    m = vload(self.m_buf, off)
                    s = vload(self.s_buf, off)
                    if const_expr(self.is_16bit):
                        x_r = vcast(
                            vload_unpack(
                                x_read,
                                r * 2 * self.cfg.t_max + off,
                                unpack_mode=UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                    else:
                        x_r = vload(x_read, r * self.cfg.t_max + off)
                    out = vdiv(vexp_sub(x_r, m, mask=full), s, mask=full)
                    if const_expr(self.is_16bit):
                        vstore_pack(
                            self.grp_out,
                            off,
                            vcast(out, self.dtype, mask=full, rounding=RoundingMode.RN),
                            mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    else:
                        vstore(self.grp_out, off, out, mask)
            if mode == 4:
                if r == 0:
                    mem_copy(
                        obj3[n, a, j0 : j0 + trt].view(trt),
                        _reinterpret(self.grp_out, shape=trt),
                    )
                else:
                    mem_copy(
                        cls2[n, (r - 1) * boxes + a, j0 : j0 + trt].view(trt),
                        _reinterpret(self.grp_out, shape=trt),
                    )
            else:
                mem_copy(
                    cls2[n, r * boxes + a, j0 : j0 + trt].view(trt),
                    _reinterpret(self.grp_out, shape=trt),
                )


class YoloPreDetectionProgram:
    def __init__(self, cfg, dtype):
        self.cfg = cfg
        self.dtype = dtype

    @host
    def run(
        self,
        x,
        coord,
        obj,
        cls,
        boxes: dtypes.int64,
        classes: dtypes.int64,
        mode: dtypes.int64,
        core_num: dtypes.int64,
        bucket_key: Constexpr[int],
    ):
        op = YoloPreDetectionKernel(self.cfg, self.dtype)
        op[core_num](x, coord, obj, cls, boxes, classes, mode)


def build_program(cfg, dtype):
    """按 (dtype, bucket) 变体键编译程序（LaunchData §参考示例：specs 具名同序）。"""
    _assert_ub_budget()
    entry = YoloPreDetectionProgram(cfg, dtype)
    return cannbotdsl.compile(
        entry.run,
        *make_specs(dtype),
        dtypes.int64,  # boxes
        dtypes.int64,  # classes
        dtypes.int64,  # mode
        dtypes.int64,  # core_num
        cfg.t_max,  # bucket_key：使同 dtype 的不同分桶进入不同调用契约
    )


def _device_vector_block_num(ref):
    device_index = ref.device.index
    if device_index is None:
        device_index = torch.npu.current_device()
    stream = torch.npu.current_stream(device_index)
    info = cannbotdsl.get_platform_info(stream=stream)
    available = int(info.vector_core_num)
    if not info.available or available <= 0:
        raise RuntimeError("no valid vector core capacity for the input stream")
    return min(available, MAX_VECTOR_BLOCK_NUM)


def yolo_pre_detection(
    x,
    boxes=3,
    coords=4,
    classes=80,
    yolo_version="V5",
    softmax=False,
    background=False,
    softmaxtree=False,
):
    """YOLO v2/v3/v5 检测前置处理公开入口；契约见模块 docstring。"""
    _validate(x, boxes, coords, classes, yolo_version, softmax, background, softmaxtree)
    mode = _derive_mode(yolo_version, softmax, background)
    if mode not in (1, 2, 3, 4):
        raise NotImplementedError(
            "mode %d is outside the implemented mode set (1, 2, 3, 4)" % mode
        )
    if not x.is_contiguous():
        x = x.contiguous()
    n, _, h, w = x.shape
    hw = h * w
    coord_data = torch.empty((n, boxes * coords, hw), dtype=x.dtype, device=x.device)
    obj_prob = torch.empty((n, boxes * hw), dtype=x.dtype, device=x.device)
    classes_prob = torch.empty((n, classes, boxes * hw), dtype=x.dtype, device=x.device)
    bucket = select_bucket(classes)
    core_num = _device_vector_block_num(x)
    with build_program(bucket, _TORCH_TO_DSL[x.dtype]) as program:
        program(x, coord_data, obj_prob, classes_prob, boxes, classes, mode, core_num)
    return coord_data, obj_prob, classes_prob


@export("yolo_pre_detection")
def export_operator():
    """发布入口（HostLaunch §6 导出契约）：3 dtype × 3 bucket = 9 变体逐一构建，
    与运行入口共用 build_program（参数契约一致）；回调重新发起编译请求（不跳过
    已有产物，底层编译缓存可命中）。Native 产物由 cannbotdsl.aot.build 收集发布。"""
    for dtype in (dtypes.float16, dtypes.bfloat16, dtypes.float32):
        for cfg in BUCKETS:
            with build_program(cfg, dtype):
                pass
