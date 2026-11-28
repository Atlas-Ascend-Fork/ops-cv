# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ruff: noqa: F821
# (io_dtype 由 PyPTO 在 codegen 阶段注入为编译期常量，静态检查器不可见)


from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf
from pypto_pro.runtime.tilingkey import TilingKeyField

FP16 = pl.DT_FP16
FP32 = pl.DT_FP32
INT32 = pl.DT_INT32
UINT32 = pl.DT_UINT32
UINT8 = pl.DT_UINT8

LANES = 64  # VF 每 chunk 64 元素
CAP = 1024  # 候选/排序容量
SEGW = 8192  # 每 (scale,anchor) 平面行最大宽度(元素)
ANCHOR_CAP = 4  # 每尺度锚框静态展开上限(=MAX_BOXES)
NSCALE = 3  # K=3 默认实例(10 输入)
NPLANE_MAX = 85  # 5 + classes 上限(classes<=80); SIMT 张量参量需静态形状
THREADS = 64  # SIMT 线程数
NUNIF = 8  # 均匀标量 tile 数
CLASS_SKIP_THR = 0.01  # 类最大得分 < 0.01 时整类不进入 NMS

# workspace 布局(字节, base = b * ws_batch)
# io 元素宽度(2/4B)由 datatype 特化决定: 输入派生平面(暂存/压缩/拼接)与本实例同 dtype,
# 其余内部平面(计数/解码/得分/排序)恒为 FP32。esz 由入口按 io_dtype 折叠为常量。
OFF_CNT = 0  # 26 x FP32: [0..23]每组计数 [24]n_cand [25]累计输出数
OFF_OFF = 128  # 26 x FP32: [0..23]每组偏移 [24]n_cand [25]累计输出数
OFF_UNIF = 512  # 8 x [1,64] FP16 均匀 tile -> [512, 1536) (内部固定区)
OFF_GRID = 2048  # 3 x (win|hin) x SEGW x FP16(内部固定区, 不随 io dtype 变化)
# 解码参数表(FP32): 复用 [1536, 2048) 空槽(512B)。
#   header [0..7]: nw, nh, iw, ih, sx, bx, sy, by
#   每组 g(g = si*boxes + a) 6 x FP32:
#     [0]coord 平面基址 a*4*s_i  [1]s_i  [2]w_i  [3]h_i  [4]bw  [5]bh
OFF_PAR = OFF_UNIF + NUNIF * LANES * 2  # = 1536, 至 OFF_GRID 还有 512B
PAR_NW = 0
PAR_NH = 1
PAR_IW = 2
PAR_IH = 3
PAR_SX = 4
PAR_BX = 5
PAR_SY = 6
PAR_BY = 7
PAR_HDR = 8
PAR_GSTRIDE = 6
PAR_ELEMS = PAR_HDR + NSCALE * ANCHOR_CAP * PAR_GSTRIDE  # 80 x FP32 = 320B <= 512B
# 图像行暂存(4 x io dtype): _decode_concat 读回后在本 launch 内重算尺度参数。
OFF_IMG = OFF_PAR + PAR_ELEMS * 4  # = 1856, 至 OFF_GRID 仍有 192B
# 候选坐标自解码起全程 f32(4 平面 x CAP); fp16 实例在最终输出窄化, fp32 实例直写。
CBOX_ELEMS = 4 * CAP
OFF_CBOX_B = OFF_GRID + NSCALE * 2 * SEGW * 2  # 4 x CAP x FP32 坐标拼接行
# _decode_concat 的段计数/段前缀/段内序号暂存(f32, 每 g 2*THREADS+1 槽)。
SEL_ELEMS = NSCALE * ANCHOR_CAP * SEGW
CHUNK_ELEMS = NSCALE * ANCHOR_CAP * (2 * THREADS + 1)
OFF_SEL_B = OFF_CBOX_B + CBOX_ELEMS * 4
# 坐标行 VF 中转副本(4 x CAP x FP32)。
OFF_CBOX2_B = OFF_SEL_B + 16384
# SIMT f32 解码 scratch(每 (g,plane) 段 SEGW 槽 f32)。
DEC_ELEMS = NSCALE * ANCHOR_CAP * 4 * SEGW
OFF_DEC_B = OFF_SEL_B + SEL_ELEMS * 2
# obj/cls 拼接候选行: 平面 0 = obj, 平面 1+j = cls_j((1+classes) x CAP x io dtype)
OFF_FLAT_B = OFF_DEC_B + DEC_ELEMS * 4
FLAT_ELEMS = (NPLANE_MAX - 4) * CAP
SCR_ELEMS = (
    NSCALE * ANCHOR_CAP * (NPLANE_MAX - 4) * CAP
)  # scratch 静态视图上界(实际 groups*(n_plane-4)*CAP)


def _off_scr_b(n_plane, boxes, esz):
    """obj/cls 逐组压缩暂存(io dtype): groups x (n_plane-4) x CAP。"""
    return OFF_FLAT_B + (n_plane - 4) * CAP * esz


def _off_score_b(n_plane, boxes, esz):
    # score 行 f32, 占 CAP*4 字节
    return _off_scr_b(n_plane, boxes, esz) + NSCALE * boxes * (n_plane - 4) * CAP * esz


def _off_recs_b(n_plane, boxes, esz):
    """per-class 排序记录分域段: classes x 8192B(t_ra, f32 [1,2048])。"""
    return _off_score_b(n_plane, boxes, esz) + (n_plane - 5) * CAP * 4


def _off_rec_b(n_plane, boxes, esz):
    # + classes x 8192B 分域段(classes = n_plane - 5); 旧 8192B rec 区域保留
    return _off_recs_b(n_plane, boxes, esz) + (n_plane - 5) * 4096 * 2


def _off_idx_b(n_plane, boxes, esz):
    return _off_rec_b(n_plane, boxes, esz) + 4096 * 2


# 每 batch 输入暂存段(io dtype): coord/obj 的 batch b 段由 VF 通路逐 chunk 拷入本段,
# 解码 SIMT launch 只接收本段派生张量。
#   coord: boxes*4 x (s0+s1+s2), 与源 [a][p][idx] 平铺序一致
#   obj  : boxes   x (s0+s1+s2), 与源 [a][cell] 平铺序一致
def _off_cpy_c_b(n_plane, boxes, esz):
    return _off_idx_b(n_plane, boxes, esz) + CAP * 4


def _off_cpy_o_b(n_plane, boxes, s0, s1, s2, esz):
    return _off_cpy_c_b(n_plane, boxes, esz) + boxes * 4 * (s0 + s1 + s2) * esz


# ws_batch 按 512B 向上对齐(与 host WsBatchBytes() 一致): 否则 boxes*(s0+s1+s2) 为奇数时
# 每 batch 步长 mod 4 = 2, batch>=1 的 workspace 基址 2B 偏置, 其上 f32 视图未按 4B 对齐。
WS_ALIGN = 512


def _ws_batch_b(n_plane, boxes, s0, s1, s2, esz):
    raw = _off_cpy_o_b(n_plane, boxes, s0, s1, s2, esz) + boxes * (s0 + s1 + s2) * esz
    return (raw + WS_ALIGN - 1) // WS_ALIGN * WS_ALIGN


@dataclass
class YoloV5DetectionOutputTiling:
    batch: int
    h0: int
    w0: int
    h1: int
    w1: int
    h2: int
    w2: int
    boxes: int
    classes: int
    s0: int
    s1: int
    s2: int
    pre_cap: int
    post_cap: int
    n_plane: int  # 5 + classes
    ws_batch: int  # 每 batch workspace 字节数(host 按 _ws_batch_b 计算，含输入暂存段)
    obj_thr: float
    score_thr: float
    iou_thr: float
    alpha: float
    f0: float
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float
    f7: float
    f8: float
    f9: float
    f10: float
    f11: float
    f12: float
    f13: float
    f14: float
    f15: float
    f16: float
    f17: float
    f18: float
    f19: float
    f20: float
    f21: float
    f22: float
    f23: float


class YoloV5DetectionOutputTilingKey:
    """bit0 relative(1=解码后不乘原图宽高) bit1 resize_origin_img_to_net(1=直接缩放)"""

    Relative = TilingKeyField(bits=1, values=[0, 1])
    ResizeDirect = TilingKeyField(bits=1, values=[0, 1])


# ============================== VF 子过程(模块级) ==============================


@pl.vector_function
def _count_pass(obj_tile, out32_tile, cols, thr):
    """obj > thr(严格) 计数; fp32 域累计保证 8192 内精确。

    fp16 实例: 载入行先 b16->b32 再比较(astype 单条只转半区, 分 ZERO/ONE 两次);
    fp32 实例: 行本身即 f32, 直接比较, 尾部用 b32 谓词屏蔽 inactive lane。
    """
    f32_mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    one32 = vf.full(1.0, f32_mask, dtype=FP32)
    zero32 = vf.full(0.0, f32_mask, dtype=FP32)
    acc = vf.full(0.0, f32_mask, dtype=FP32)
    for col in pl.range(0, cols, LANES):
        active = pl.min(LANES, cols - col)
        if io_dtype == pl.DT_FP16:
            tail = vf.update_mask(active, dtype=FP16)
            v16 = vf.load_align(obj_tile, [0, col])
            v = vf.astype(v16, tail, dtype=FP32, layout=pl.CastLayout.ZERO)
            vo = vf.astype(v16, tail, dtype=FP32, layout=pl.CastLayout.ONE)
            pe = vf.gt(v, thr, f32_mask)
            po = vf.gt(vo, thr, f32_mask)
            se = vf.select(one32, zero32, pe)
            so = vf.select(one32, zero32, po)
            ce = vf.reduce_sum(se, f32_mask)
            co = vf.reduce_sum(so, f32_mask)
            cnt = vf.add(ce, co, f32_mask)
        else:
            tail = vf.update_mask(active, dtype=FP32)
            v = vf.load_align(obj_tile, [0, col])
            p = vf.gt(v, thr, tail)
            s = vf.select(one32, zero32, p)
            cnt = vf.reduce_sum(s, tail)
        acc = vf.add(acc, cnt, f32_mask)
    vf.store_align(out32_tile, acc, f32_mask, [0, 0])


@pl.vector_function
def _compress_plane(src_tile, obj_tile, out_tile, cols, thr):
    """AR squeeze 单平面压缩(流与谓词位宽一致: fp16 实例 b16, fp32 实例 b32),
    压缩结果自 tile 列 0 起顺序存放。"""
    vf.clear_spr()
    align = vf.unalign_reg_for_store()
    for col in pl.range(0, cols, LANES):
        active = pl.min(LANES, cols - col)
        if io_dtype == pl.DT_FP16:
            tail = vf.update_mask(active, dtype=FP16)
        else:
            tail = vf.update_mask(active, dtype=FP32)
        ov = vf.load_align(obj_tile, [0, col])
        pred = vf.gt(ov, thr, tail)
        v = vf.load_align(src_tile, [0, col])
        sqz = vf.squeeze(v, pred, gather_mode=pl.SqueezeMode.STORE_REG)
        vf.squeeze_store_unalign(out_tile, sqz, align)
    vf.squeeze_store_unalign_post(out_tile, align)
    vf.mem_bar()


@pl.vector_function
def _copy_prefix(src_tile, dst_tile, cols):
    """压缩行前缀拷贝(SEGW 宽源 -> CAP 宽目的): 仅 [0,cols) 有效段落 GM。"""
    for col in pl.range(0, cols, LANES):
        active = pl.min(LANES, cols - col)
        if io_dtype == pl.DT_FP16:
            tail = vf.update_mask(active, dtype=FP16)
        else:
            tail = vf.update_mask(active, dtype=FP32)
        v = vf.load_align(src_tile, [0, col])
        vf.store_align(dst_tile, v, tail, [0, col])


@pl.vector_function(mode="simt", max_threads=THREADS)
def _decode_concat(
    cv0,
    cv1,
    cv2,
    ob0,
    ob1,
    ob2,
    imgst,
    dst,
    cbox,
    ws_chunk,
    ws_cnt,
    boxes,
    alpha,
    thr,
    n_plane,
    h0,
    w0,
    h1,
    w1,
    h2,
    w2,
    s0,
    s1,
    s2,
    f0,
    f1,
    f2,
    f3,
    f4,
    f5,
    f6,
    f7,
    f8,
    f9,
    f10,
    f11,
    f12,
    f13,
    f14,
    f15,
    f16,
    f17,
    f18,
    f19,
    f20,
    f21,
    f22,
    f23,
):
    """每 batch 单次 SIMT launch 解码全部 (scale,anchor) 组并完成坐标拼接。

    f32 语义:
      尺度参数(sx/bx/sy/by/nw/nh/iw/ih 全程 f32, 不经 fp16 量化);
      wbox = exp(alpha*log(2σw))*bw/net_w*s_x ; hbox 同理 bh/net_h*s_y
      x = ((2σx-0.5)+win)/w_i*s_x + b_x ; y 同理(hin)
      win/hin 网格索引先转 fp16 再转回 f32
      relative==0: 解码后乘原图宽高
      x1 = x-wbox/2+1 ; px1 = max((x1-1)*img_w, 0) ; px2 = min(x2*img_w, img_w-1)
      (单侧裁剪; NaN 传播见下方回填代码)
    坐标平面布局: cv{0,1,2}[0, abase + p*s_i + idx], p∈{0:σx,1:σy,2:σh,3:σw},
      abase = a*4*s_i。
    组号 g = si*boxes + a; dst scratch 每 (g,plane) 段 SEGW 槽 f32, 组间互斥。
    """
    tid = pl.simt.linear_thread_idx()
    two = pl.simt.cast(2.0, pl.DT_FP32)
    half = pl.simt.cast(0.5, pl.DT_FP32)
    one = pl.simt.cast(1.0, pl.DT_FP32)
    zero = pl.simt.cast(0.0, pl.DT_FP32)
    alf = pl.simt.cast(alpha, pl.DT_FP32)
    # ---- 尺度参数 ----
    # imgst 为 img_info 的 4 个原值(io dtype); 以下 f32 链与 _prologue 一致。
    if io_dtype == pl.DT_FP16:
        nw = pl.simt.cast(imgst[0, 1], pl.DT_FP32)
        nh = pl.simt.cast(imgst[0, 0], pl.DT_FP32)
        iw = pl.simt.cast(imgst[0, 3], pl.DT_FP32)
        ih = pl.simt.cast(imgst[0, 2], pl.DT_FP32)
    else:
        nw = imgst[0, 1]
        nh = imgst[0, 0]
        iw = imgst[0, 3]
        ih = imgst[0, 2]
    iwd = iw
    if iw == zero:
        iwd = one
    ihd = ih
    if ih == zero:
        ihd = one
    if ResizeDirect == 1:  # noqa: F821  直接缩放: s=1,b=0
        new_w = nw
        new_h = nh
    else:
        if nw / iwd < nh / ihd:
            new_w = nw
            new_h = nw * ihd / iwd
        else:
            new_w = nh * iwd / ihd
            new_h = nh
    if new_w == zero:
        new_w = one
    if new_h == zero:
        new_h = one
    sx = nw / new_w
    bx = (1.0 - sx) / 2.0
    sy = nh / new_h
    by = (1.0 - sy) / 2.0
    iwm1 = iw - one
    ihm1 = ih - one
    chunk = SEGW // THREADS  # 每线程连续段长
    thr_s = pl.simt.cast(thr, pl.DT_FP32)
    capf = pl.simt.cast(CAP, pl.DT_FP32)
    # 组级解码裁剪: 组前累计候选数已达 CAP 时, 本组候选全部被丢弃, 无需解码
    # 坐标读/写均为连续段, syncthreads 保证本 launch 内可见性。
    pl.simt.syncthreads()
    cap_i = pl.simt.cast(CAP, pl.DT_INT32)
    zi = pl.simt.cast(0, pl.DT_INT32)
    oi = pl.simt.cast(1, pl.DT_INT32)
    zero32 = pl.simt.cast(0.0, pl.DT_FP32)
    # 组前缀偏移/候选数在本 launch 内由 ws_cnt 重算。
    running = pl.simt.cast(0.0, pl.DT_FP32)
    for si in pl.range(0, NSCALE):
        if si == 0:
            g_si = s0
        elif si == 1:
            g_si = s1
        else:
            g_si = s2
        for a in pl.range(0, boxes):
            g = si * boxes + a
            # 段长由标量实参重算
            s_i = g_si
            if si == 0:
                w_i = w0
                h_i = h0
            elif si == 1:
                w_i = w1
                h_i = h1
            else:
                w_i = w2
                h_i = h2
            abase = a * 4 * s_i
            # 每组 2*THREADS+1 槽(段计数 | 段前缀 | 串行游标), 互不重叠
            gslot = g * (2 * THREADS + 1)
            slot_c = gslot + tid
            slot_p = gslot + THREADS + tid
            run_slot = gslot + 2 * THREADS
            # 本线程连续段的幸存计数(GM 累加, 无循环携带标量)
            ws_chunk[0, slot_c] = zero32
            pl.simt.syncthreads()
            for k in pl.range(0, chunk):
                cell = tid * chunk + k
                if cell < s_i:  # 仅有效单元(每 anchor 段长 s_i, SEGW 为容量)
                    if io_dtype == pl.DT_FP16:
                        if si == 0:
                            v = pl.simt.cast(ob0[0, a * s_i + cell], pl.DT_FP32)
                        elif si == 1:
                            v = pl.simt.cast(ob1[0, a * s_i + cell], pl.DT_FP32)
                        else:
                            v = pl.simt.cast(ob2[0, a * s_i + cell], pl.DT_FP32)
                    else:
                        if si == 0:
                            v = ob0[0, a * s_i + cell]
                        elif si == 1:
                            v = ob1[0, a * s_i + cell]
                        else:
                            v = ob2[0, a * s_i + cell]
                    if v > thr_s:
                        prev = pl.simt.cast(
                            ws_chunk[0, slot_c],
                            pl.DT_INT32,
                            mode=pl.RoundMode.CAST_ROUND,
                        )
                        ws_chunk[0, slot_c] = pl.simt.cast(
                            prev + 1, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                        )
            pl.simt.syncthreads()
            # 线程 0 串行段前缀(升序稳定: 段 t 起点 = 前 t 段计数和)
            if tid == 0:
                ws_chunk[0, run_slot] = zero32
                cutd = pl.simt.cast(s_i, pl.DT_INT32)
                si32 = pl.simt.cast(s_i, pl.DT_INT32)
                for t in pl.range(0, THREADS):
                    rv = pl.simt.cast(
                        ws_chunk[0, run_slot], pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND
                    )
                    ws_chunk[0, gslot + THREADS + t] = pl.simt.cast(
                        rv, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                    )
                    ge = pl.simt.min(pl.simt.max(rv - cap_i, zi), oi)
                    cand = pl.simt.cast(t * chunk, pl.DT_INT32) * ge + si32 * (oi - ge)
                    cutd = pl.simt.min(cutd, cand)
                    ws_chunk[0, run_slot] = pl.simt.cast(
                        rv
                        + pl.simt.cast(
                            ws_chunk[0, gslot + t],
                            pl.DT_INT32,
                            mode=pl.RoundMode.CAST_ROUND,
                        ),
                        pl.DT_FP32,
                        mode=pl.RoundMode.CAST_ROUND,
                    )
                # 暂存段内列上界, 待 n 计算后按"本组是否还有可用行"决定是否清零
                ws_chunk[0, 140] = pl.simt.cast(
                    cutd, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                )
            pl.simt.syncthreads()
            base = pl.simt.cast(
                ws_chunk[0, slot_p], pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND
            )
            off = pl.simt.cast(
                pl.simt.min(running, capf), pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND
            )
            # 组计数取本 launch 内逐线程计数汇总(run_slot 串行扫描尾值)。
            cnt = pl.simt.cast(
                ws_chunk[0, run_slot], pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND
            )
            room = cap_i - off
            n = pl.simt.min(cnt, room)  # CAP 截断; off==CAP 时 n=0(该组全弃)
            limit = off + n
            running = running + cnt
            if tid == 0:
                # 本组无可用行(n==0)时压缩列上界置 0, 整组压缩跳过; 否则沿用段内上界
                nz = pl.simt.min(n, oi)
                ws_cnt[0, 12 + g] = pl.simt.cast(
                    pl.simt.cast(
                        ws_chunk[0, 140], pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND
                    )
                    * nz,
                    pl.DT_FP32,
                    mode=pl.RoundMode.CAST_ROUND,
                )

            # ---- 解码段裁剪: 仅段前缀 base < n 的线程段含可用候选 ----
            if base < n:
                # biases 槽 2g/2g+1(f0..f23, g = si*boxes + a <= 11)
                if g == 0:
                    bwf = f0
                    bhf = f1
                elif g == 1:
                    bwf = f2
                    bhf = f3
                elif g == 2:
                    bwf = f4
                    bhf = f5
                elif g == 3:
                    bwf = f6
                    bhf = f7
                elif g == 4:
                    bwf = f8
                    bhf = f9
                elif g == 5:
                    bwf = f10
                    bhf = f11
                elif g == 6:
                    bwf = f12
                    bhf = f13
                elif g == 7:
                    bwf = f14
                    bhf = f15
                elif g == 8:
                    bwf = f16
                    bhf = f17
                elif g == 9:
                    bwf = f18
                    bhf = f19
                elif g == 10:
                    bwf = f20
                    bhf = f21
                else:
                    bwf = f22
                    bhf = f23
                wif = pl.simt.cast(w_i, pl.DT_FP32)
                hif = pl.simt.cast(h_i, pl.DT_FP32)
                gbase = g * 4 * SEGW
                for k in pl.range(0, chunk):
                    idx = tid * chunk + k
                    if idx < s_i:
                        # 非候选 cell 不解码(后续拼接/贪心只读取 obj>thr 的 cell), 提前过滤
                        if io_dtype == pl.DT_FP16:
                            if si == 0:
                                ov = pl.simt.cast(ob0[0, a * s_i + idx], pl.DT_FP32)
                            elif si == 1:
                                ov = pl.simt.cast(ob1[0, a * s_i + idx], pl.DT_FP32)
                            else:
                                ov = pl.simt.cast(ob2[0, a * s_i + idx], pl.DT_FP32)
                        else:
                            if si == 0:
                                ov = ob0[0, a * s_i + idx]
                            elif si == 1:
                                ov = ob1[0, a * s_i + idx]
                            else:
                                ov = ob2[0, a * s_i + idx]
                        if ov > thr_s:
                            r = idx // w_i
                            c = idx - r * w_i
                            if io_dtype == pl.DT_FP16:
                                # fp16 实例: 网格索引先转 fp16 再转回 f32
                                wq = pl.simt.cast(
                                    pl.simt.cast(
                                        c, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                                    ),
                                    pl.DT_FP16,
                                    mode=pl.RoundMode.CAST_ROUND,
                                )
                                hq = pl.simt.cast(
                                    pl.simt.cast(
                                        r, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                                    ),
                                    pl.DT_FP16,
                                    mode=pl.RoundMode.CAST_ROUND,
                                )
                                wv = pl.simt.cast(wq, pl.DT_FP32)
                                hv = pl.simt.cast(hq, pl.DT_FP32)
                            else:
                                wv = pl.simt.cast(
                                    c, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                                )
                                hv = pl.simt.cast(
                                    r, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                                )
                            # coord 平面读取: 尺度维三选一
                            if io_dtype == pl.DT_FP16:
                                if si == 0:
                                    sxv = pl.simt.cast(
                                        cv0[0, abase + 0 * s_i + idx], pl.DT_FP32
                                    )
                                    syv = pl.simt.cast(
                                        cv0[0, abase + 1 * s_i + idx], pl.DT_FP32
                                    )
                                    shv = pl.simt.cast(
                                        cv0[0, abase + 2 * s_i + idx], pl.DT_FP32
                                    )
                                    swv = pl.simt.cast(
                                        cv0[0, abase + 3 * s_i + idx], pl.DT_FP32
                                    )
                                elif si == 1:
                                    sxv = pl.simt.cast(
                                        cv1[0, abase + 0 * s_i + idx], pl.DT_FP32
                                    )
                                    syv = pl.simt.cast(
                                        cv1[0, abase + 1 * s_i + idx], pl.DT_FP32
                                    )
                                    shv = pl.simt.cast(
                                        cv1[0, abase + 2 * s_i + idx], pl.DT_FP32
                                    )
                                    swv = pl.simt.cast(
                                        cv1[0, abase + 3 * s_i + idx], pl.DT_FP32
                                    )
                                else:
                                    sxv = pl.simt.cast(
                                        cv2[0, abase + 0 * s_i + idx], pl.DT_FP32
                                    )
                                    syv = pl.simt.cast(
                                        cv2[0, abase + 1 * s_i + idx], pl.DT_FP32
                                    )
                                    shv = pl.simt.cast(
                                        cv2[0, abase + 2 * s_i + idx], pl.DT_FP32
                                    )
                                    swv = pl.simt.cast(
                                        cv2[0, abase + 3 * s_i + idx], pl.DT_FP32
                                    )
                            else:
                                if si == 0:
                                    sxv = cv0[0, abase + 0 * s_i + idx]
                                    syv = cv0[0, abase + 1 * s_i + idx]
                                    shv = cv0[0, abase + 2 * s_i + idx]
                                    swv = cv0[0, abase + 3 * s_i + idx]
                                elif si == 1:
                                    sxv = cv1[0, abase + 0 * s_i + idx]
                                    syv = cv1[0, abase + 1 * s_i + idx]
                                    shv = cv1[0, abase + 2 * s_i + idx]
                                    swv = cv1[0, abase + 3 * s_i + idx]
                                else:
                                    sxv = cv2[0, abase + 0 * s_i + idx]
                                    syv = cv2[0, abase + 1 * s_i + idx]
                                    shv = cv2[0, abase + 2 * s_i + idx]
                                    swv = cv2[0, abase + 3 * s_i + idx]
                            # ---- (2σ)^α: ln -> *alpha -> exp ----
                            # σ=0 时 ln(0) 在本 SIMT log 上返回 NaN(参考实现为 -inf);
                            # alpha 由 host 保证 >0, 故 exp(alpha*(-inf))=0, 这里直接置 0。
                            two_sw = two * swv
                            if two_sw == zero:
                                e_sw = zero
                            else:
                                ln_sw = pl.simt.log(two_sw)
                                e_sw = pl.simt.exp(alf * ln_sw)
                            wbox = e_sw * bwf / nw * sx
                            two_sh = two * shv
                            if two_sh == zero:
                                e_sh = zero
                            else:
                                ln_sh = pl.simt.log(two_sh)
                                e_sh = pl.simt.exp(alf * ln_sh)
                            hbox = e_sh * bhf / nh * sy
                            # ---- x/y 解码 ----
                            tx = two * sxv
                            tx = tx - half
                            tx = tx + wv
                            x = tx / wif
                            # 与 golden 的 f32 逐位语义对齐: "q*sx + bx" 若被编译器融合为 FMA,
                            # 中间乘积不单独舍入, 与 golden 的两次舍入相差 1~2 ulp; 该偏差会把
                            # σ=0 时严格等高的退化框放大成 ~1e-5 px 伪高度, 令 iou_threshold=0
                            # 的 NMS 误抑制。显式 fma(x, sx, 0) 强制乘积先舍入, 再做独立加法。
                            x = pl.simt.fma(x, sx, zero)
                            x = x + bx
                            ty = two * syv
                            ty = ty - half
                            ty = ty + hv
                            y = ty / hif
                            # 同上: 强制 "q*sy" 先舍入, 再与 by 相加, 复现 golden 的舍入顺序。
                            y = pl.simt.fma(y, sy, zero)
                            y = y + by
                            if Relative == 0:  # noqa: F821  解码后乘原图宽高
                                x = x * iw
                                y = y * ih
                                wbox = wbox * iw
                                hbox = hbox * ih
                            # ---- 角点 + 单侧裁剪(+1/-1 字面序) ----
                            hw = wbox / two
                            hh = hbox / two
                            x1 = x - hw + one
                            y1 = y - hh + one
                            x2 = x + hw
                            y2 = y + hh
                            # 单侧裁剪 NaN 传播: pl.simt.max/min 遇 NaN 返回另一操作数,
                            # 而 numpy maximum/minimum 原样传播 NaN, 故以 v!=v 判定后回填。
                            t_x1c = (x1 - one) * iw
                            t_y1c = (y1 - one) * ih
                            t_x2c = x2 * iw
                            t_y2c = y2 * ih
                            px1 = pl.simt.max(t_x1c, zero)
                            py1 = pl.simt.max(t_y1c, zero)
                            px2 = pl.simt.min(t_x2c, iwm1)
                            py2 = pl.simt.min(t_y2c, ihm1)
                            if t_x1c != t_x1c:
                                px1 = t_x1c
                            if t_y1c != t_y1c:
                                py1 = t_y1c
                            if t_x2c != t_x2c:
                                px2 = t_x2c
                            if t_y2c != t_y2c:
                                py2 = t_y2c
                            # ---- f32 写 GM scratch(仅最终输出窄化 fp16) ----
                            dst[0, gbase + 0 * SEGW + idx] = px1
                            dst[0, gbase + 1 * SEGW + idx] = py1
                            dst[0, gbase + 2 * SEGW + idx] = px2
                            dst[0, gbase + 3 * SEGW + idx] = py2
            # ③ 顺序写本段幸存单元 f32 坐标(同 launch 内读解码结果; 段内序号驻 GM 槽)
            ws_chunk[0, slot_c] = zero32
            pl.simt.syncthreads()
            for k in pl.range(0, chunk):
                cell = tid * chunk + k
                if cell < s_i:
                    if io_dtype == pl.DT_FP16:
                        if si == 0:
                            v = pl.simt.cast(ob0[0, a * s_i + cell], pl.DT_FP32)
                        elif si == 1:
                            v = pl.simt.cast(ob1[0, a * s_i + cell], pl.DT_FP32)
                        else:
                            v = pl.simt.cast(ob2[0, a * s_i + cell], pl.DT_FP32)
                    else:
                        if si == 0:
                            v = ob0[0, a * s_i + cell]
                        elif si == 1:
                            v = ob1[0, a * s_i + cell]
                        else:
                            v = ob2[0, a * s_i + cell]
                    if v > thr_s:
                        rr = pl.simt.cast(
                            ws_chunk[0, slot_c],
                            pl.DT_INT32,
                            mode=pl.RoundMode.CAST_ROUND,
                        )
                        row = off + base + rr
                        if row < limit:
                            cbox[0, 0 * CAP + row] = dst[0, (g * 4 + 0) * SEGW + cell]
                            cbox[0, 1 * CAP + row] = dst[0, (g * 4 + 1) * SEGW + cell]
                            cbox[0, 2 * CAP + row] = dst[0, (g * 4 + 2) * SEGW + cell]
                            cbox[0, 3 * CAP + row] = dst[0, (g * 4 + 3) * SEGW + cell]
                        ws_chunk[0, slot_c] = pl.simt.cast(
                            rr + 1, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                        )
    # [n_cand, CAP) 坐标清零(得分哨兵行, NMS 不读)
    ncand = pl.simt.cast(
        pl.simt.min(running, capf), pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND
    )
    # 候选总数落 ws_cnt[24](f32 槽), 供贪心按候选数/阈值位置收紧记录扫描上界。
    if tid == 0:
        ws_cnt[0, 24] = pl.simt.cast(ncand, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND)
    for p in pl.range(0, 4):
        for idx in pl.range(ncand + tid, CAP, THREADS):
            cbox[0, p * CAP + idx] = zero32


@pl.vector_function
def _fill_idx(idx_tile):
    """排序索引 tile: 0..CAP-1 (静态界循环 + uint32 arange)。"""
    u32_mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=UINT32)
    for chunk in pl.range(0, CAP // LANES):
        col = chunk * LANES
        seq = vf.arange(col, dtype=UINT32)
        vf.store_align(idx_tile, seq, u32_mask, [0, col])


@pl.vector_function
def _copy_row(src_tile, dst_tile):
    f32_mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    for col in pl.range(0, CAP, LANES):
        v = vf.load_align(src_tile, [0, col])
        vf.store_align(dst_tile, v, f32_mask, [0, col])


@pl.vector_function(mode="simt", max_threads=THREADS)
def _score_build(ws_flat, score_out, ws_cnt, groups, classes, thr):
    """类 j 得分行(f32, CAP 宽): s = obj.astype(f32)*cls.astype(f32);
    s>thr(严格)保留 f32 积, 否则 -1.0 哨兵。

    ws_flat 只存 obj/cls 平面: obj 行 = ws_flat[0*CAP+k], cls_j 行 = ws_flat[cls_off+k];
    输出行 = score_out[row_off+k], score 段按类分域。
    VF b16->b32 astype 为压缩式, 无法产出连续 f32 行, 故得分链用 SIMT 标量实现。
    [n_cand, CAP) 恒为 -1 哨兵。"""
    tid = pl.simt.linear_thread_idx()
    thr_s = pl.simt.cast(thr, pl.DT_FP32)
    neg1 = pl.simt.cast(-1.0, pl.DT_FP32)
    capf = pl.simt.cast(CAP, pl.DT_FP32)
    # n_cand 由 ws_cnt 本地重算。
    running = pl.simt.cast(0.0, pl.DT_FP32)
    for g in pl.range(0, groups):
        running = running + ws_cnt[0, g]
    n_cand = pl.simt.cast(
        pl.simt.min(running, capf), pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND
    )
    # 全类一次 launch 内串行: 每类只做 CAP 宽行级乘/比较, 省去逐类 launch 开销。
    for j in pl.range(0, classes):
        cls_off = (1 + j) * CAP
        row_off = j * CAP
        for k in pl.range(tid, CAP, THREADS):
            if k < n_cand:
                if io_dtype == pl.DT_FP16:
                    ov = pl.simt.cast(ws_flat[0, 0 * CAP + k], pl.DT_FP32)
                    cv = pl.simt.cast(ws_flat[0, cls_off + k], pl.DT_FP32)
                else:
                    ov = ws_flat[0, 0 * CAP + k]
                    cv = ws_flat[0, cls_off + k]
                s = ov * cv
                if s > thr_s:
                    score_out[0, row_off + k] = s
                else:
                    score_out[0, row_off + k] = neg1
            else:
                score_out[0, row_off + k] = neg1


# ============================== SIMT 子过程(模块级) ==============================


@pl.vector_function(mode="simt", max_threads=THREADS)
def _prologue(
    imgrow,
    ws_unif,
    ws_grid,
    ws_off,
    ws_par,
    h0,
    w0,
    h1,
    w1,
    h2,
    w2,
    s0,
    s1,
    s2,
    boxes,
    f0,
    f1,
    f2,
    f3,
    f4,
    f5,
    f6,
    f7,
    f8,
    f9,
    f10,
    f11,
    f12,
    f13,
    f14,
    f15,
    f16,
    f17,
    f18,
    f19,
    f20,
    f21,
    f22,
    f23,
):
    """尺度参数 + 网格整数链 + 偏移区初始化。

    尺度参数(nw/nh/iw/ih/sx/bx/sy/by)与每组参数
    (abase=a*4*s_i, s_i, w_i, h_i, bw, bh)以 f32 写入 GM 参数表 ws_par(布局见 OFF_PAR)。
    biases 槽 2g/2g+1(g = si*boxes + a), SIMT 内以 if/elif 选槽。
    """
    tid = pl.simt.linear_thread_idx()
    zero16 = pl.simt.cast(0.0, pl.DT_FP16, mode=pl.RoundMode.CAST_ROUND)
    zero = pl.simt.cast(0.0, pl.DT_FP32)
    one = pl.simt.cast(1.0, pl.DT_FP32)
    if tid == 0:
        # FP16->FP32 加宽转换仅支持 CAST_NONE(精确无损); fp32 实例原值即 f32
        if io_dtype == pl.DT_FP16:
            nh = pl.simt.cast(imgrow[0, 0], pl.DT_FP32)
            nw = pl.simt.cast(imgrow[0, 1], pl.DT_FP32)
            ih = pl.simt.cast(imgrow[0, 2], pl.DT_FP32)
            iw = pl.simt.cast(imgrow[0, 3], pl.DT_FP32)
        else:
            nh = imgrow[0, 0]
            nw = imgrow[0, 1]
            ih = imgrow[0, 2]
            iw = imgrow[0, 3]
        iwd = iw
        if iw == zero:
            iwd = one
        ihd = ih
        if ih == zero:
            ihd = one
        if ResizeDirect == 1:  # noqa: F821  直接缩放: s=1,b=0
            new_w = nw
            new_h = nh
        else:
            # 宽限制维时 new_w=net_w, 否则 new_h=net_h。
            if nw / iwd < nh / ihd:
                new_w = nw
                new_h = nw * ihd / iwd
            else:
                new_w = nh * iwd / ihd
                new_h = nh
        if new_w == zero:
            new_w = one
        if new_h == zero:
            new_h = one
        sx = nw / new_w
        bx = (1.0 - sx) / 2.0
        sy = nh / new_h
        by = (1.0 - sy) / 2.0
        ws_unif[0, 0 * LANES] = pl.simt.cast(
            sx, pl.DT_FP16, mode=pl.RoundMode.CAST_ROUND
        )
        ws_unif[0, 1 * LANES] = pl.simt.cast(
            bx, pl.DT_FP16, mode=pl.RoundMode.CAST_ROUND
        )
        ws_unif[0, 2 * LANES] = pl.simt.cast(
            sy, pl.DT_FP16, mode=pl.RoundMode.CAST_ROUND
        )
        ws_unif[0, 3 * LANES] = pl.simt.cast(
            by, pl.DT_FP16, mode=pl.RoundMode.CAST_ROUND
        )
        ws_unif[0, 4 * LANES] = pl.simt.cast(
            nw, pl.DT_FP16, mode=pl.RoundMode.CAST_ROUND
        )
        ws_unif[0, 5 * LANES] = pl.simt.cast(
            nh, pl.DT_FP16, mode=pl.RoundMode.CAST_ROUND
        )
        ws_unif[0, 6 * LANES] = pl.simt.cast(
            iw, pl.DT_FP16, mode=pl.RoundMode.CAST_ROUND
        )
        ws_unif[0, 7 * LANES] = pl.simt.cast(
            ih, pl.DT_FP16, mode=pl.RoundMode.CAST_ROUND
        )
        ws_off[0, 24] = pl.simt.cast(0.0, pl.DT_FP32)
        ws_off[0, 25] = pl.simt.cast(0.0, pl.DT_FP32)
        # 参数表 header(f32 全精度, 不经 fp16 量化)
        ws_par[0, PAR_NW] = nw
        ws_par[0, PAR_NH] = nh
        ws_par[0, PAR_IW] = iw
        ws_par[0, PAR_IH] = ih
        ws_par[0, PAR_SX] = sx
        ws_par[0, PAR_BX] = bx
        ws_par[0, PAR_SY] = sy
        ws_par[0, PAR_BY] = by
    # ---- 解码参数表每组行: 每线程写自己组(tid -> g), 6 x f32 ----
    ngrp = NSCALE * boxes
    if tid < ngrp:
        g = tid
        si = g // boxes
        a = g - si * boxes
        if si == 0:
            ww = w0
            hh = h0
            ss = s0
        elif si == 1:
            ww = w1
            hh = h1
            ss = s1
        else:
            ww = w2
            hh = h2
            ss = s2
        pg = PAR_HDR + g * PAR_GSTRIDE
        ws_par[0, pg + 0] = pl.simt.cast(
            a * 4 * ss, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
        )
        ws_par[0, pg + 1] = pl.simt.cast(ss, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND)
        ws_par[0, pg + 2] = pl.simt.cast(ww, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND)
        ws_par[0, pg + 3] = pl.simt.cast(hh, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND)
        # biases 槽 2g/2g+1(f0..f23, g = si*boxes + a <= 11)
        if g == 0:
            bw = f0
            bh = f1
        elif g == 1:
            bw = f2
            bh = f3
        elif g == 2:
            bw = f4
            bh = f5
        elif g == 3:
            bw = f6
            bh = f7
        elif g == 4:
            bw = f8
            bh = f9
        elif g == 5:
            bw = f10
            bh = f11
        elif g == 6:
            bw = f12
            bh = f13
        elif g == 7:
            bw = f14
            bh = f15
        elif g == 8:
            bw = f16
            bh = f17
        elif g == 9:
            bw = f18
            bh = f19
        elif g == 10:
            bw = f20
            bh = f21
        else:
            bw = f22
            bh = f23
        ws_par[0, pg + 4] = bw
        ws_par[0, pg + 5] = bh
    pl.simt.syncthreads()
    # 均匀 tile 广播: 全体线程铺满 8 个 tile 的各自 lane
    for k in pl.range(0, 8):
        v = ws_unif[0, k * LANES]
        ws_unif[0, k * LANES + tid] = v
    # ---- 网格索引: windex[r,c]=c, hindex[r,c]=r ----
    for idx in pl.range(tid, SEGW, THREADS):
        for si in pl.range(0, NSCALE):
            if si == 0:
                hh = h0
                ww = w0
            elif si == 1:
                hh = h1
                ww = w1
            else:
                hh = h2
                ww = w2
            if idx < hh * ww:
                r = idx // ww
                c = idx - r * ww
                cf = pl.simt.cast(
                    pl.simt.cast(c, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND),
                    pl.DT_FP16,
                    mode=pl.RoundMode.CAST_ROUND,
                )
                rf = pl.simt.cast(
                    pl.simt.cast(r, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND),
                    pl.DT_FP16,
                    mode=pl.RoundMode.CAST_ROUND,
                )
                ws_grid[0, (si * 2 + 0) * SEGW + idx] = cf
                ws_grid[0, (si * 2 + 1) * SEGW + idx] = rf
            else:
                ws_grid[0, (si * 2 + 0) * SEGW + idx] = zero16
                ws_grid[0, (si * 2 + 1) * SEGW + idx] = zero16
    # 偏移区清零(计数区由 pass1 覆写)
    for g in pl.range(tid, 24, THREADS):
        ws_off[0, g] = pl.simt.cast(0.0, pl.DT_FP32)


@pl.vector_function(mode="simt", max_threads=THREADS)
def _concat_flat(ws_scr, ws_flat, ws_cnt, n_plane, groups, post_cap):
    """组间拼接(obj/cls 平面): scratch(io dtype 压缩行)按本地重算的
    off[g]=min(前缀和,CAP) 落位到 CAP 宽拼接行, 按 CAP 截断; [n_cand, CAP) 清零。
    各组落位区间按前缀结构互斥; 本 launch 只做前缀拷贝与尾部清零。
    坐标平面(f32 cbox)已在 _decode_concat 同一次 launch 内写入。
    """
    tid = pl.simt.linear_thread_idx()
    if io_dtype == pl.DT_FP16:
        zero_io = pl.simt.cast(0.0, pl.DT_FP16, mode=pl.RoundMode.CAST_ROUND)
    else:
        zero_io = pl.simt.cast(0.0, pl.DT_FP32)
    cap_i = pl.simt.cast(CAP, pl.DT_INT32)
    capf = pl.simt.cast(CAP, pl.DT_FP32)
    nc = n_plane - 4  # obj + classes 平面数
    # 前缀偏移在本 launch 内由 ws_cnt 重算。
    running = pl.simt.cast(0.0, pl.DT_FP32)
    for g in pl.range(0, groups):
        off = pl.simt.cast(
            pl.simt.min(running, capf), pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND
        )
        cnt = pl.simt.cast(ws_cnt[0, g], pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND)
        room = cap_i - off
        n = pl.simt.min(cnt, room)  # CAP 截断; off==CAP 时 n=0(该组全弃)
        for p in pl.range(0, nc):
            src_base = (g * nc + p) * CAP
            for idx in pl.range(tid, n, THREADS):
                ws_flat[0, p * CAP + off + idx] = ws_scr[0, src_base + idx]
        running = running + cnt
    ncand = pl.simt.cast(
        pl.simt.min(running, capf), pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND
    )
    if post_cap != 1:
        for p in pl.range(0, nc):
            for idx in pl.range(ncand + tid, CAP, THREADS):
                ws_flat[0, p * CAP + idx] = zero_io


@pl.vector_function(mode="simt", max_threads=THREADS)
def _top1_output(
    ws_flat, ws_cbox, ws_chunk, ws_cnt, out_box_v, out_num, classes, thr, post_cap
):
    """post_cap==1 的等价快路径: 输出 = 类序中第一个存在"得分>阈值"候选的类的最大候选。

    贪心语义(post_cap=1): kept 集为空, 首个类中的第一条 > 阈值候选必被保留并立即填满
    输出; 类内稳定降序 => 第一条即该类最大得分(并列取最小候选序号)。类最大分 < 0.01
    的类按 CLASS_SKIP_THR 跳过。逐类扫描并在命中后停止, 免去全类 CAP 宽排序与得分行。
    所有 syncthreads 均无条件执行(条件只包计算, 不包 barrier), 避免线程间分歧。
    临时槽(ws_chunk): [0,THREADS) 线程局部最大分, [THREADS,2*THREADS) 线程局部最小序号,
    [128] 完成标志, [129] 类最大分, [131] 命中标志。
    """
    tid = pl.simt.linear_thread_idx()
    thr_s = pl.simt.cast(thr, pl.DT_FP32)
    neg1 = pl.simt.cast(-1.0, pl.DT_FP32)
    zero = pl.simt.cast(0.0, pl.DT_FP32)
    one = pl.simt.cast(1.0, pl.DT_FP32)
    skip_thr = pl.simt.cast(CLASS_SKIP_THR, pl.DT_FP32)
    cap_i = pl.simt.cast(CAP, pl.DT_INT32)
    n_c = pl.simt.cast(ws_cnt[0, 24], pl.DT_INT32, mode=pl.RoundMode.CAST_ROUND)
    if tid == 0:
        if n_c == 0:
            ws_chunk[0, 128] = one
        else:
            ws_chunk[0, 128] = zero
        out_num[0, 0] = pl.simt.cast(0, pl.DT_INT32)
    pl.simt.syncthreads()
    for j in pl.range(0, classes):
        done = ws_chunk[0, 128]
        lmax = neg1
        for k in pl.range(tid, CAP, THREADS):
            if done == zero and k < n_c:
                if io_dtype == pl.DT_FP16:
                    ov = pl.simt.cast(ws_flat[0, 0 * CAP + k], pl.DT_FP32)
                    cv = pl.simt.cast(ws_flat[0, (1 + j) * CAP + k], pl.DT_FP32)
                else:
                    ov = ws_flat[0, 0 * CAP + k]
                    cv = ws_flat[0, (1 + j) * CAP + k]
                sv = ov * cv
                if sv > lmax:
                    lmax = sv
        ws_chunk[0, tid] = lmax
        pl.simt.syncthreads()
        if tid == 0:
            if done == zero:
                mx = neg1
                for t in pl.range(0, THREADS):
                    v = ws_chunk[0, t]
                    if v > mx:
                        mx = v
                ws_chunk[0, 129] = mx
                if mx > thr_s and mx >= skip_thr:
                    ws_chunk[0, 131] = one
                else:
                    ws_chunk[0, 131] = zero
            else:
                ws_chunk[0, 131] = zero
        pl.simt.syncthreads()
        hit = ws_chunk[0, 131]
        mx2 = ws_chunk[0, 129]
        lidx = cap_i
        for k in pl.range(tid, CAP, THREADS):
            if hit != zero and k < n_c:
                if io_dtype == pl.DT_FP16:
                    ov = pl.simt.cast(ws_flat[0, 0 * CAP + k], pl.DT_FP32)
                    cv = pl.simt.cast(ws_flat[0, (1 + j) * CAP + k], pl.DT_FP32)
                else:
                    ov = ws_flat[0, 0 * CAP + k]
                    cv = ws_flat[0, (1 + j) * CAP + k]
                sv = ov * cv
                if sv == mx2 and k < lidx:
                    lidx = pl.simt.cast(k, pl.DT_INT32)
        ws_chunk[0, THREADS + tid] = pl.simt.cast(
            lidx, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
        )
        pl.simt.syncthreads()
        if tid == 0:
            if hit != zero:
                idx = cap_i
                for t in pl.range(0, THREADS):
                    vv = pl.simt.cast(
                        ws_chunk[0, THREADS + t],
                        pl.DT_INT32,
                        mode=pl.RoundMode.CAST_ROUND,
                    )
                    idx = pl.simt.min(idx, vv)
                out_num[0, 0] = pl.simt.cast(1, pl.DT_INT32)
                bx1 = ws_cbox[0, 0 * CAP + idx]
                by1 = ws_cbox[0, 1 * CAP + idx]
                bx2 = ws_cbox[0, 2 * CAP + idx]
                by2 = ws_cbox[0, 3 * CAP + idx]
                nx1 = pl.simt.min(bx1, bx2)
                nx2 = pl.simt.max(bx1, bx2)
                ny1 = pl.simt.min(by1, by2)
                ny2 = pl.simt.max(by1, by2)
                if bx1 != bx1:
                    nx1 = bx1
                    nx2 = bx1
                if bx2 != bx2:
                    nx1 = bx2
                    nx2 = bx2
                if by1 != by1:
                    ny1 = by1
                    ny2 = by1
                if by2 != by2:
                    ny1 = by2
                    ny2 = by2
                if io_dtype == pl.DT_FP16:
                    out_box_v[0, 0 * post_cap] = pl.simt.cast(
                        nx1, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT
                    )
                    out_box_v[0, 1 * post_cap] = pl.simt.cast(
                        ny1, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT
                    )
                    out_box_v[0, 2 * post_cap] = pl.simt.cast(
                        nx2, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT
                    )
                    out_box_v[0, 3 * post_cap] = pl.simt.cast(
                        ny2, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT
                    )
                    out_box_v[0, 4 * post_cap] = pl.simt.cast(
                        mx2, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT
                    )
                    out_box_v[0, 5 * post_cap] = pl.simt.cast(
                        pl.simt.cast(j, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND),
                        pl.DT_FP16,
                        mode=pl.RoundMode.CAST_ROUND,
                    )
                else:
                    out_box_v[0, 0 * post_cap] = nx1
                    out_box_v[0, 1 * post_cap] = ny1
                    out_box_v[0, 2 * post_cap] = nx2
                    out_box_v[0, 3 * post_cap] = ny2
                    out_box_v[0, 4 * post_cap] = mx2
                    out_box_v[0, 5 * post_cap] = pl.simt.cast(
                        j, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                    )
                ws_chunk[0, 128] = one
        pl.simt.syncthreads()


@pl.vector_function(mode="simt", max_threads=THREADS)
def _greedy_all(
    rec_val,
    rec_idx,
    ws_cbox,
    ws_kbox,
    out_box_v,
    out_num,
    classes,
    pre_cap,
    post_cap,
    score_thr,
    iou_thr,
    n_cand,
):
    """全类贪心 NMS 单次 launch: 逐类按记录序遍历(稳定降序), 与本类已保留集合比对。

    rec_val/rec_idx: f32/u32 视图, 行 j 起点 j*2048, 记录 k 的值@k*2、索引@k*2+1。
    ws_cbox: f32 坐标拼接行(plane p = x1/y1/x2/y2)。
    ws_kbox: 本类已保留框的 f32 副本, IoU 全程 f32。
    类内抑制域: [base_j, total_i); 跨类仅共享 post_cap 截断与输出行地址。
    pre_cap: 每类参与 NMS 的候选上限(第 pre_cap 个 score>阈值候选之后不再取)。
    类短路: 类最大得分 <0.01 时该类不进入 NMS。
    坐标进入 IoU 前无条件取 (min,max) 交换, 退化框修复后参与抑制。
    NaN: max/min 遇 NaN 返回另一操作数, 以 v!=v 判定后回填, 与 numpy 逐值一致。
    输出: fp16 实例坐标为唯一窄化点(CAST_RINT)、score 列由 f32 记录值窄化;
    fp32 实例坐标/得分直写。
    """
    tid = pl.simt.linear_thread_idx()
    if tid == 0:
        thr_s = pl.simt.cast(score_thr, pl.DT_FP32)
        thr_i = pl.simt.cast(iou_thr, pl.DT_FP32)
        zf = pl.simt.cast(0.0, pl.DT_FP32)
        cap_i = pl.simt.cast(CAP, pl.DT_INT32)
        post_i = pl.simt.cast(post_cap, pl.DT_INT32)
        zi = pl.simt.cast(0, pl.DT_INT32)
        oi = pl.simt.cast(1, pl.DT_INT32)
        # 排序行中正分记录必落在前 n_cand 个: 记录扫描上界先收紧到 min(n_cand, CAP)。
        kcap = pl.simt.min(n_cand, cap_i)
        skip_thr = pl.simt.cast(CLASS_SKIP_THR, pl.DT_FP32)
        # 全部类在同一次 launch 内串行, total_i 只在寄存器内跨类携带。
        # 循环携带变量须常量占位初始化(F00002): examined/base_j/skip_j 每类重置,
        # total_i 从 0 起步。
        examined = pl.simt.cast(0, pl.DT_INT32)
        total_i = pl.simt.cast(0, pl.DT_INT32)
        base_j = pl.simt.cast(0, pl.DT_INT32)
        skip_j = pl.simt.cast(0, pl.DT_INT32)
        for j in pl.range(0, classes):
            examined = pl.simt.cast(0, pl.DT_INT32)
            base_j = total_i
            skip_j = pl.simt.cast(0, pl.DT_INT32)
            # 记录已按得分稳定降序排列, 首记录即该类最大得分。
            jmax = rec_val[0, j * 2048]
            if jmax < skip_thr:
                skip_j = pl.simt.cast(1, pl.DT_INT32)
            # 记录降序排列: 若第 pre_cap 个记录(下标 pre_cap-1)仍 > 阈值, 则前 pre_cap 个
            # 全为正分, examined 必在前 pre_cap 次内到达 pre_cap, 扫描上界可收到 pre_cap。
            pre_i = pl.simt.cast(pre_cap, pl.DT_INT32)
            kstop = kcap
            vpre = rec_val[0, j * 2048 + (pre_i - 1) * 2]
            if pre_i < kcap and vpre > thr_s:
                kstop = pre_i
            # 输出已满(post_cap)时本轮类不再产出: 0/1 因子(纯算术)直接作用在循环上界
            kfull = pl.simt.min(pl.simt.max(post_i - total_i, zi), oi)
            # 类短路(jmax<0.01)或输出已满时 0 次迭代: 纯算术因子, 避免条件重赋值
            kskip = oi - skip_j
            for k in pl.range(0, kstop * kfull * kskip):
                if skip_j == 0 and examined < pre_cap and total_i < post_cap:
                    sv = rec_val[0, j * 2048 + k * 2]
                    if sv > thr_s:
                        # 增量须显式 cast 到 INT32, 否则循环携带变量类型推断失败(F00002)
                        examined = examined + pl.simt.cast(1, pl.DT_INT32)
                        t = rec_idx[0, j * 2048 + k * 2 + 1]
                        # 坐标直接读 f32 拼接行
                        bx1 = ws_cbox[0, 0 * CAP + t]
                        by1 = ws_cbox[0, 1 * CAP + t]
                        bx2 = ws_cbox[0, 2 * CAP + t]
                        by2 = ws_cbox[0, 3 * CAP + t]
                        # 进入 IoU 前无条件取 (min,max) 交换(对齐 A2/A3 exchange_coordinate),
                        # 退化框修复后参与抑制; 用交换前原值并行求值避免串行覆盖。
                        # NaN 以 v!=v 判定后回填, 与 numpy minimum/maximum 一致。
                        nx1 = pl.simt.min(bx1, bx2)
                        nx2 = pl.simt.max(bx1, bx2)
                        ny1 = pl.simt.min(by1, by2)
                        ny2 = pl.simt.max(by1, by2)
                        if bx1 != bx1:
                            nx1 = bx1
                            nx2 = bx1
                        if bx2 != bx2:
                            nx1 = bx2
                            nx2 = bx2
                        if by1 != by1:
                            ny1 = by1
                            ny2 = by1
                        if by2 != by2:
                            ny1 = by2
                            ny2 = by2
                        bx1 = nx1
                        bx2 = nx2
                        by1 = ny1
                        by2 = ny2
                        supp = 0
                        # iou 在循环外常量初始化(F00004), 每 q 重置后按 den!=0 求值
                        iou = zf
                        # 仅比对当前类已保留行 [base_j, total_i); [0, base_j) 为先前各类保留框
                        for q in pl.range(base_j, total_i):
                            # 读 f32 保留框副本
                            qx1 = ws_kbox[0, 0 * CAP + q]
                            qy1 = ws_kbox[0, 1 * CAP + q]
                            qx2 = ws_kbox[0, 2 * CAP + q]
                            qy2 = ws_kbox[0, 3 * CAP + q]
                            kx1 = pl.simt.max(bx1, qx1)
                            ky1 = pl.simt.max(by1, qy1)
                            kx2 = pl.simt.min(bx2, qx2)
                            ky2 = pl.simt.min(by2, qy2)
                            iwq = pl.simt.max(kx2 - kx1, zf)
                            ihq = pl.simt.max(ky2 - ky1, zf)
                            inter = iwq * ihq
                            at = (bx2 - bx1) * (by2 - by1)
                            aq = (qx2 - qx1) * (qy2 - qy1)
                            den = at + aq - inter
                            # 每个 q 独立判定 den!=0, 不得沿用上一 q 的 iou。
                            iou = zf
                            if den != zf:
                                iou = inter / den
                            # 不用 break(嵌套循环下 F00002); supp 置位后不再命中, 语义等价。
                            if supp == 0 and iou > thr_i:
                                supp = 1
                        if supp == 0:
                            # 保存 f32 保留框副本
                            if total_i < cap_i:
                                ws_kbox[0, 0 * CAP + total_i] = bx1
                                ws_kbox[0, 1 * CAP + total_i] = by1
                                ws_kbox[0, 2 * CAP + total_i] = bx2
                                ws_kbox[0, 3 * CAP + total_i] = by2
                            if io_dtype == pl.DT_FP16:
                                # fp16 实例: 唯一坐标窄化点 f32 -> fp16(CAST_RINT, 同 np.float16)
                                out_box_v[0, 0 * post_cap + total_i] = pl.simt.cast(
                                    bx1, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT
                                )
                                out_box_v[0, 1 * post_cap + total_i] = pl.simt.cast(
                                    by1, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT
                                )
                                out_box_v[0, 2 * post_cap + total_i] = pl.simt.cast(
                                    bx2, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT
                                )
                                out_box_v[0, 3 * post_cap + total_i] = pl.simt.cast(
                                    by2, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT
                                )
                                # score 列: f32 -> fp16(round-half-even, 同 np.float16)
                                out_box_v[0, 4 * post_cap + total_i] = pl.simt.cast(
                                    sv, pl.DT_FP16, mode=pl.RoundMode.CAST_RINT
                                )
                                jf = pl.simt.cast(
                                    pl.simt.cast(
                                        j, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                                    ),
                                    pl.DT_FP16,
                                    mode=pl.RoundMode.CAST_ROUND,
                                )
                                out_box_v[0, 5 * post_cap + total_i] = jf
                            else:
                                # fp32 实例: 坐标/得分已是 f32, 直写
                                out_box_v[0, 0 * post_cap + total_i] = bx1
                                out_box_v[0, 1 * post_cap + total_i] = by1
                                out_box_v[0, 2 * post_cap + total_i] = bx2
                                out_box_v[0, 3 * post_cap + total_i] = by2
                                out_box_v[0, 4 * post_cap + total_i] = sv
                                out_box_v[0, 5 * post_cap + total_i] = pl.simt.cast(
                                    j, pl.DT_FP32, mode=pl.RoundMode.CAST_ROUND
                                )
                            total_i = total_i + pl.simt.cast(1, pl.DT_INT32)
                    # 不用 else: break(记录降序, 后续同样低于阈值, 由 if 自然跳过)。
        out_num[0, 0] = total_i


# ============================== 主入口 ==============================


@pl.jit(
    auto_mutex=True,
    tiling_key=YoloV5DetectionOutputTilingKey,
    datatype={"x": "io_dtype"},
)
def yolo_v5_detection_output(
    x: pl.Ptr[pl.DT_UINT8],
    box_out: pl.Ptr[pl.DT_UINT8],
    box_out_num: pl.Ptr[pl.DT_INT32],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: YoloV5DetectionOutputTiling,
):
    # io_dtype 为 datatype 特化的编译期常量(fp16/fp32 各编译一份实例), 下列 if 在解析期折叠。
    # 输入派生平面(暂存/压缩/拼接)与本实例同 dtype; 计数/解码/得分/排序内部平面恒为 FP32。
    if io_dtype == pl.DT_FP16:
        esz = 2
    else:
        esz = 4
    # x 为 DYNAMIC 输入(list-tensor)描述符指针, pl.dynamic_input_ptr(x, i) 取成员地址。
    # 成员序: [0..2]=coord_i, [3..5]=obj_i, [6..8]=cls_i, [9]=img_info; shape 取自 tiling。
    coord0 = pl.dynamic_input_ptr(x, 0)
    coord1 = pl.dynamic_input_ptr(x, 1)
    coord2 = pl.dynamic_input_ptr(x, 2)
    obj0 = pl.dynamic_input_ptr(x, 3)
    obj1 = pl.dynamic_input_ptr(x, 4)
    obj2 = pl.dynamic_input_ptr(x, 5)
    cls0 = pl.dynamic_input_ptr(x, 6)
    cls1 = pl.dynamic_input_ptr(x, 7)
    cls2 = pl.dynamic_input_ptr(x, 8)
    img_info = pl.dynamic_input_ptr(x, 9)
    b = pl.get_block_idx()
    if b < tiling.batch:
        bsz = tiling.batch
        boxes4 = tiling.boxes * 4
        np_ = tiling.n_plane
        nc_ = np_ - 4  # obj/cls 平面数
        # coord 由 SIMT 按平面基址直读; obj/cls 需 3D 视图供 VF 行载。
        o0 = pl.make_tensor(
            obj0,
            [bsz, tiling.boxes, tiling.s0],
            [tiling.boxes * tiling.s0, tiling.s0, 1],
            dtype=io_dtype,
        )
        o1 = pl.make_tensor(
            obj1,
            [bsz, tiling.boxes, tiling.s1],
            [tiling.boxes * tiling.s1, tiling.s1, 1],
            dtype=io_dtype,
        )
        o2 = pl.make_tensor(
            obj2,
            [bsz, tiling.boxes, tiling.s2],
            [tiling.boxes * tiling.s2, tiling.s2, 1],
            dtype=io_dtype,
        )
        k0 = pl.make_tensor(
            cls0,
            [bsz, tiling.classes, tiling.s0],
            [tiling.classes * tiling.s0, tiling.s0, 1],
            dtype=io_dtype,
        )
        k1 = pl.make_tensor(
            cls1,
            [bsz, tiling.classes, tiling.s1],
            [tiling.classes * tiling.s1, tiling.s1, 1],
            dtype=io_dtype,
        )
        k2 = pl.make_tensor(
            cls2,
            [bsz, tiling.classes, tiling.s2],
            [tiling.classes * tiling.s2, tiling.s2, 1],
            dtype=io_dtype,
        )
        img_b = pl.addptr(img_info, b * 4 * esz)
        imgrow = pl.make_tensor(img_b, [1, 4], [4, 1], dtype=io_dtype)
        # SIMT launch 张量参量须静态形状; box_out 以 1D 视图传入,
        # 体内按 c*post_cap+i 线性化(SIMT 标量下标不读自定义 stride)。
        out_v = pl.make_tensor(
            pl.addptr(box_out, b * 6 * tiling.post_cap * esz),
            [1, 6 * CAP],
            [6 * CAP, 1],
            dtype=io_dtype,
        )
        outn_v = pl.make_tensor(
            pl.addptr(box_out_num, b * 8), [1, 8], [8, 1], dtype=pl.DT_INT32
        )

        wsb = pl.addptr(workspace, b * tiling.ws_batch)
        ws_unif = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_UNIF), dtype=pl.DT_FP16),
            [1, NUNIF * LANES],
            [NUNIF * LANES, 1],
            dtype=pl.DT_FP16,
        )
        # 解码参数表(f32)
        ws_par = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_PAR), dtype=pl.DT_FP32),
            [1, PAR_ELEMS],
            [PAR_ELEMS, 1],
            dtype=pl.DT_FP32,
        )
        # 图像行暂存(io dtype x4)
        ws_img = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_IMG), dtype=io_dtype),
            [1, 4],
            [4, 1],
            dtype=io_dtype,
        )
        ws_grid = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_GRID), dtype=pl.DT_FP16),
            [1, NSCALE * 2 * SEGW],
            [NSCALE * 2 * SEGW, 1],
            dtype=pl.DT_FP16,
        )
        ws_cnt = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_CNT), dtype=pl.DT_FP32),
            [1, 26],
            [26, 1],
            dtype=pl.DT_FP32,
        )
        ws_off = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_OFF), dtype=pl.DT_FP32),
            [1, 26],
            [26, 1],
            dtype=pl.DT_FP32,
        )
        # 坐标拼接候选行(f32, 行宽 CAP): plane p = x1/y1/x2/y2
        ws_cbox = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_CBOX_B), dtype=pl.DT_FP32),
            [1, CBOX_ELEMS],
            [CBOX_ELEMS, 1],
            dtype=pl.DT_FP32,
        )
        # 坐标行 VF 中转副本
        ws_cbox2 = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_CBOX2_B), dtype=pl.DT_FP32),
            [1, CBOX_ELEMS],
            [CBOX_ELEMS, 1],
            dtype=pl.DT_FP32,
        )
        # 段计数/段前缀/段内序号暂存(f32)
        ws_chunk = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_SEL_B), dtype=pl.DT_FP32),
            [1, CHUNK_ELEMS],
            [CHUNK_ELEMS, 1],
            dtype=pl.DT_FP32,
        )
        # obj/cls 拼接候选行(行宽 CAP): plane 0 = obj, plane 1+j = cls_j
        ws_flat = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_FLAT_B), dtype=io_dtype),
            [1, FLAT_ELEMS],
            [FLAT_ELEMS, 1],
            dtype=io_dtype,
        )
        # 逐组压缩暂存(静态视图上界; 实际用量 groups*(n_plane-4)*CAP)
        ws_scr = pl.make_tensor(
            pl.make_ptr(
                pl.addptr(wsb, _off_scr_b(np_, tiling.boxes, esz)), dtype=io_dtype
            ),
            [1, SCR_ELEMS],
            [SCR_ELEMS, 1],
            dtype=io_dtype,
        )
        # SIMT f32 解码 scratch(每 (g,plane) 段 SEGW 槽, addr=(g*4+p)*SEGW+idx)
        ws_dec = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_DEC_B), dtype=pl.DT_FP32),
            [1, DEC_ELEMS],
            [DEC_ELEMS, 1],
            dtype=pl.DT_FP32,
        )
        # NMS 已保留框 f32 副本(复用解码 scratch 区起始 4 x CAP; 解码后区空闲)
        ws_kbox = pl.make_tensor(
            pl.make_ptr(pl.addptr(wsb, OFF_DEC_B), dtype=pl.DT_FP32),
            [1, CBOX_ELEMS],
            [CBOX_ELEMS, 1],
            dtype=pl.DT_FP32,
        )
        # score 段(f32, 按类分域 classes x CAP*4B)
        ws_score32 = pl.make_tensor(
            pl.make_ptr(
                pl.addptr(wsb, _off_score_b(np_, tiling.boxes, esz)), dtype=pl.DT_FP32
            ),
            [1, (NPLANE_MAX - 5) * CAP],
            [(NPLANE_MAX - 5) * CAP, 1],
            dtype=pl.DT_FP32,
        )
        # per-class 记录段: 行 j = j*2048 元素, 值@k*2, 索引(u32 视图)@k*2+1
        ws_rec32f = pl.make_tensor(
            pl.make_ptr(
                pl.addptr(wsb, _off_recs_b(np_, tiling.boxes, esz)), dtype=pl.DT_FP32
            ),
            [1, (NPLANE_MAX - 5) * 2048],
            [(NPLANE_MAX - 5) * 2048, 1],
            dtype=pl.DT_FP32,
        )
        ws_rec32 = pl.make_tensor(
            pl.make_ptr(
                pl.addptr(wsb, _off_recs_b(np_, tiling.boxes, esz)), dtype=pl.DT_UINT32
            ),
            [1, (NPLANE_MAX - 5) * 2048],
            [(NPLANE_MAX - 5) * 2048, 1],
            dtype=pl.DT_UINT32,
        )
        ws_idx = pl.make_tensor(
            pl.make_ptr(
                pl.addptr(wsb, _off_idx_b(np_, tiling.boxes, esz)), dtype=pl.DT_UINT32
            ),
            [1, CAP],
            [CAP, 1],
            dtype=pl.DT_UINT32,
        )

        # ---- 网格 + 尺度参数 (SIMT) ----
        with pl.section_vector():
            _prologue[THREADS](
                imgrow,
                ws_unif,
                ws_grid,
                ws_off,
                ws_par,
                tiling.h0,
                tiling.w0,
                tiling.h1,
                tiling.w1,
                tiling.h2,
                tiling.w2,
                tiling.s0,
                tiling.s1,
                tiling.s2,
                tiling.boxes,
                tiling.f0,
                tiling.f1,
                tiling.f2,
                tiling.f3,
                tiling.f4,
                tiling.f5,
                tiling.f6,
                tiling.f7,
                tiling.f8,
                tiling.f9,
                tiling.f10,
                tiling.f11,
                tiling.f12,
                tiling.f13,
                tiling.f14,
                tiling.f15,
                tiling.f16,
                tiling.f17,
                tiling.f18,
                tiling.f19,
                tiling.f20,
                tiling.f21,
                tiling.f22,
                tiling.f23,
            )
        # SIMT launch 不参与 pipe event 对, 须以 bar_all 等其执行完并排空本核流水,
        # 后续 VF 读 ws_par/ws_unif/ws_grid/ws_off 才有保证。
        pl.system.bar_all()
        pl.system.dsb()
        pl.system.dcci(ws_par)
        pl.system.dcci(ws_unif)
        pl.system.dcci(ws_grid)
        pl.system.dcci(ws_off)

        # ---- 计数 pass ----
        # UB 行 tile dtype 随 io dtype(SEGW 元素): fp16 行 16KB, fp32 行 32KB,
        # 因此两实例使用各自的静态地址表(死区复用: 行 tile 与排序段按相位互不重叠)。
        tt_row = pl.TileType(
            shape=[1, SEGW], dtype=io_dtype, target_memory=pl.MemorySpace.Vec
        )
        tt_cnt = pl.TileType(
            shape=[1, LANES],
            dtype=FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[1, 1],
        )
        tt_capf = pl.TileType(
            shape=[1, CAP], dtype=FP32, target_memory=pl.MemorySpace.Vec
        )
        if io_dtype == pl.DT_FP16:
            A_OBJ = 0x0000
            A_C0 = 0x4200
            A_OUT = 0x2D600
            A_CNT = 0x31800
            A_CPY = 0x11000
            A_RELAY = 0x10000
        else:
            A_OBJ = 0x0000
            A_C0 = 0x8000
            A_OUT = 0x10000
            A_CPY = 0x18000
            A_RELAY = 0x20000
            A_CNT = 0x21000
        g_obj = pl.make_tile_group(type=tt_row, addrs=[A_OBJ], mutex_ids=[0])
        g_c0 = pl.make_tile_group(type=tt_row, addrs=[A_C0], mutex_ids=[0])
        g_out = pl.make_tile_group(type=tt_row, addrs=[A_OUT], mutex_ids=[0])
        g_cnt = pl.make_tile_group(type=tt_cnt, addrs=[A_CNT], mutex_ids=[0])
        # 输入暂存拷贝 tile([1,SEGW], io dtype), 逐 chunk set_validshape 限定拷贝量
        g_cpy = pl.make_tile_group(type=tt_row, addrs=[A_CPY], mutex_ids=[0])
        # 坐标行 VF 中转 tile(f32, [1,CAP])
        g_relay = pl.make_tile_group(type=tt_capf, addrs=[A_RELAY], mutex_ids=[0])

        # 尺度维张量三选一(o0/o1/o2 形状互异)无法用运行时分支合并(phi 类型不一致,
        # 报 F00004), 故 NSCALE 静态展开; 锚框维保留 pl.range + guard。
        # 组号 g = i*boxes + a(i 尺度外层)。

        with pl.section_vector():
            for a in pl.range(0, ANCHOR_CAP):
                if a < tiling.boxes:
                    g = a
                    t_obj = g_obj.next()
                    pl.load(t_obj, o0, [b, a, 0])
                    t_cnt = g_cnt.next()
                    _count_pass(t_obj, t_cnt, tiling.s0, tiling.obj_thr)
                    pl.store(ws_cnt, t_cnt, [0, g])
            for a in pl.range(0, ANCHOR_CAP):
                if a < tiling.boxes:
                    g = tiling.boxes + a
                    t_obj = g_obj.next()
                    pl.load(t_obj, o1, [b, a, 0])
                    t_cnt = g_cnt.next()
                    _count_pass(t_obj, t_cnt, tiling.s1, tiling.obj_thr)
                    pl.store(ws_cnt, t_cnt, [0, g])
            for a in pl.range(0, ANCHOR_CAP):
                if a < tiling.boxes:
                    g = 2 * tiling.boxes + a
                    t_obj = g_obj.next()
                    pl.load(t_obj, o2, [b, a, 0])
                    t_cnt = g_cnt.next()
                    _count_pass(t_obj, t_cnt, tiling.s2, tiling.obj_thr)
                    pl.store(ws_cnt, t_cnt, [0, g])
        # ---- 解码 + 压缩 + 平面驻留(尺度维静态展开, 块序 i=0,1,2) ----
        with pl.section_vector():
            # ws_cnt 由 VF(MTE3)写、SIMT(V)读。SIMT launch 不参与 pipe event 对,
            # 须以 bar_all 排空本核流水保证 VF 的 GM 写先落盘。
            pl.system.bar_all()
            # ---- 先把本 batch coord/obj 经 VF 通路暂存到 workspace, 再启动解码 launch ----
            # 解码 SIMT launch 只接收 workspace 派生张量, 不直接接收 dynamic_input_ptr 派生张量。
            # 源 batch b 段在张量内连续, 逐 chunk 以 set_validshape 限定拷贝量。
            # cvX/obX 视图仅供 MTE2 行载, 形状取静态上界(实际访问量由 valid_shape 约束)。
            cv0 = pl.make_tensor(
                pl.make_ptr(
                    pl.addptr(coord0, b * boxes4 * tiling.s0 * esz), dtype=io_dtype
                ),
                [1, ANCHOR_CAP * 4 * SEGW],
                [ANCHOR_CAP * 4 * SEGW, 1],
                dtype=io_dtype,
            )
            cv1 = pl.make_tensor(
                pl.make_ptr(
                    pl.addptr(coord1, b * boxes4 * tiling.s1 * esz), dtype=io_dtype
                ),
                [1, ANCHOR_CAP * 4 * SEGW],
                [ANCHOR_CAP * 4 * SEGW, 1],
                dtype=io_dtype,
            )
            cv2 = pl.make_tensor(
                pl.make_ptr(
                    pl.addptr(coord2, b * boxes4 * tiling.s2 * esz), dtype=io_dtype
                ),
                [1, ANCHOR_CAP * 4 * SEGW],
                [ANCHOR_CAP * 4 * SEGW, 1],
                dtype=io_dtype,
            )
            ob0 = pl.make_tensor(
                pl.make_ptr(
                    pl.addptr(obj0, b * tiling.boxes * tiling.s0 * esz),
                    dtype=io_dtype,
                ),
                [1, ANCHOR_CAP * SEGW],
                [ANCHOR_CAP * SEGW, 1],
                dtype=io_dtype,
            )
            ob1 = pl.make_tensor(
                pl.make_ptr(
                    pl.addptr(obj1, b * tiling.boxes * tiling.s1 * esz),
                    dtype=io_dtype,
                ),
                [1, ANCHOR_CAP * SEGW],
                [ANCHOR_CAP * SEGW, 1],
                dtype=io_dtype,
            )
            ob2 = pl.make_tensor(
                pl.make_ptr(
                    pl.addptr(obj2, b * tiling.boxes * tiling.s2 * esz),
                    dtype=io_dtype,
                ),
                [1, ANCHOR_CAP * SEGW],
                [ANCHOR_CAP * SEGW, 1],
                dtype=io_dtype,
            )
            # 暂存段基址与各尺度偏移(coord: boxes*4*s_i, obj: boxes*s_i, 按尺度累计)
            cpy_c = _off_cpy_c_b(np_, tiling.boxes, esz)
            cpy_o = _off_cpy_o_b(
                np_, tiling.boxes, tiling.s0, tiling.s1, tiling.s2, esz
            )
            n_c0 = boxes4 * tiling.s0
            n_c1 = boxes4 * tiling.s1
            n_c2 = boxes4 * tiling.s2
            n_o0 = tiling.boxes * tiling.s0
            n_o1 = tiling.boxes * tiling.s1
            n_o2 = tiling.boxes * tiling.s2
            # 拷贝目的视图(coord/obj 各尺度连续段)
            cp_c = pl.make_tensor(
                pl.make_ptr(pl.addptr(wsb, cpy_c), dtype=io_dtype),
                [1, ANCHOR_CAP * 4 * SEGW],
                [ANCHOR_CAP * 4 * SEGW, 1],
                dtype=io_dtype,
            )
            cp_o = pl.make_tensor(
                pl.make_ptr(pl.addptr(wsb, cpy_o), dtype=io_dtype),
                [1, ANCHOR_CAP * SEGW],
                [ANCHOR_CAP * SEGW, 1],
                dtype=io_dtype,
            )
            t_cpy = g_cpy.next()
            # 本 batch 图像行 4 x io dtype -> 暂存段, 供解码 launch 读回重算尺度参数
            pl.set_validshape(t_cpy, [1, 4])
            pl.load(t_cpy, imgrow, [0, 0])
            pl.store(ws_img, t_cpy, [0, 0])
            # coord 三尺度(源 [a][p][idx] 平铺 -> 暂存同序)
            for off in pl.range(0, n_c0, SEGW):
                cnt = pl.min(SEGW, n_c0 - off)
                pl.set_validshape(t_cpy, [1, cnt])
                pl.load(t_cpy, cv0, [0, off])
                pl.store(cp_c, t_cpy, [0, off])
            for off in pl.range(0, n_c1, SEGW):
                cnt = pl.min(SEGW, n_c1 - off)
                pl.set_validshape(t_cpy, [1, cnt])
                pl.load(t_cpy, cv1, [0, off])
                pl.store(cp_c, t_cpy, [0, n_c0 + off])
            for off in pl.range(0, n_c2, SEGW):
                cnt = pl.min(SEGW, n_c2 - off)
                pl.set_validshape(t_cpy, [1, cnt])
                pl.load(t_cpy, cv2, [0, off])
                pl.store(cp_c, t_cpy, [0, n_c0 + n_c1 + off])
            # obj 三尺度(源 [a][cell] 平铺 -> 暂存同序)
            for off in pl.range(0, n_o0, SEGW):
                cnt = pl.min(SEGW, n_o0 - off)
                pl.set_validshape(t_cpy, [1, cnt])
                pl.load(t_cpy, ob0, [0, off])
                pl.store(cp_o, t_cpy, [0, off])
            for off in pl.range(0, n_o1, SEGW):
                cnt = pl.min(SEGW, n_o1 - off)
                pl.set_validshape(t_cpy, [1, cnt])
                pl.load(t_cpy, ob1, [0, off])
                pl.store(cp_o, t_cpy, [0, n_o0 + off])
            for off in pl.range(0, n_o2, SEGW):
                cnt = pl.min(SEGW, n_o2 - off)
                pl.set_validshape(t_cpy, [1, cnt])
                pl.load(t_cpy, ob2, [0, off])
                pl.store(cp_o, t_cpy, [0, n_o0 + n_o1 + off])
            # 暂存写(MTE3) 必须全部落盘后才能发起下面的 SIMT launch:
            # sync_src/sync_dst 只建立 MTE3->V 的 event 对, 实测不足以约束 SIMT VF
            # 调用的发起时机(真机偶发读到上一用例残留在该 GM 段的旧值), 故以
            # bar_all 排空本核全部流水。
            pl.system.bar_all()
            # 暂存段/计数由 VF 写、SIMT 读, 补 dsb+dcci 保证可见性。
            pl.system.dsb()
            pl.system.dcci(cp_c)
            pl.system.dcci(cp_o)
            pl.system.dcci(ws_img)
            pl.system.dcci(ws_cnt)
            # ---- 单次 SIMT launch 解码全部 (scale,anchor) 组 ----
            # 每组参数由本 launch 按标量实参重算, 图像尺度参数由 ws_img 读回重算;
            # 实参全部为 workspace 派生张量(abase=a*4*s_i; obj=a*s_i+cell)。
            # 注: cpy_c/cpy_o 为字节偏移, n_c*/n_o* 为元素数, 视图基址须乘 esz(io 元素宽度)。
            wcv1 = pl.make_tensor(
                pl.make_ptr(pl.addptr(wsb, cpy_c + n_c0 * esz), dtype=io_dtype),
                [1, ANCHOR_CAP * 4 * SEGW],
                [ANCHOR_CAP * 4 * SEGW, 1],
                dtype=io_dtype,
            )
            wcv2 = pl.make_tensor(
                pl.make_ptr(
                    pl.addptr(wsb, cpy_c + (n_c0 + n_c1) * esz), dtype=io_dtype
                ),
                [1, ANCHOR_CAP * 4 * SEGW],
                [ANCHOR_CAP * 4 * SEGW, 1],
                dtype=io_dtype,
            )
            wob1 = pl.make_tensor(
                pl.make_ptr(pl.addptr(wsb, cpy_o + n_o0 * esz), dtype=io_dtype),
                [1, ANCHOR_CAP * SEGW],
                [ANCHOR_CAP * SEGW, 1],
                dtype=io_dtype,
            )
            wob2 = pl.make_tensor(
                pl.make_ptr(
                    pl.addptr(wsb, cpy_o + (n_o0 + n_o1) * esz), dtype=io_dtype
                ),
                [1, ANCHOR_CAP * SEGW],
                [ANCHOR_CAP * SEGW, 1],
                dtype=io_dtype,
            )
            _decode_concat[THREADS](
                cp_c,
                wcv1,
                wcv2,
                cp_o,
                wob1,
                wob2,
                ws_img,
                ws_dec,
                ws_cbox,
                ws_chunk,
                ws_cnt,
                tiling.boxes,
                tiling.alpha,
                tiling.obj_thr,
                np_,
                tiling.h0,
                tiling.w0,
                tiling.h1,
                tiling.w1,
                tiling.h2,
                tiling.w2,
                tiling.s0,
                tiling.s1,
                tiling.s2,
                tiling.f0,
                tiling.f1,
                tiling.f2,
                tiling.f3,
                tiling.f4,
                tiling.f5,
                tiling.f6,
                tiling.f7,
                tiling.f8,
                tiling.f9,
                tiling.f10,
                tiling.f11,
                tiling.f12,
                tiling.f13,
                tiling.f14,
                tiling.f15,
                tiling.f16,
                tiling.f17,
                tiling.f18,
                tiling.f19,
                tiling.f20,
                tiling.f21,
                tiling.f22,
                tiling.f23,
            )
            # 坐标拼接行写后 dsb+dcci, 供后续 launch 读取。
            # SIMT launch 的完成同样只能由 bar_all 保证, 故先排空再 dcci。
            pl.system.bar_all()
            pl.system.dsb()
            pl.system.dcci(ws_cbox)

            pl.system.dcci(ws_cnt)
            n_cand_i = pl.astype(pl.getval(ws_cnt, 24), pl.DT_INT32)
            for a in pl.range(0, ANCHOR_CAP):
                if a < tiling.boxes:
                    g = a
                    # 本组候选数(计数 pass 已落 ws_cnt): 为 0 时本组所有平面都无有效候选,
                    # 直接跳过压缩与写回; 否则只写 [0,cnt) 前缀, 不再整行拷贝 CAP。
                    cnt_g = pl.min(pl.astype(pl.getval(ws_cnt, g), pl.DT_INT32), CAP)
                    cols_g = pl.astype(pl.getval(ws_cnt, 12 + g), pl.DT_INT32)
                    if cnt_g > 0 and cols_g > 0:
                        t_obj = g_obj.next()
                        pl.load(t_obj, o0, [b, a, 0])
                        t_out = g_out.next()
                        _compress_plane(t_obj, t_obj, t_out, cols_g, tiling.obj_thr)
                        pl.set_validshape(t_out, [1, cnt_g])
                        pl.store(ws_scr, t_out, [0, (g * nc_ + 0) * CAP])
                        for j in pl.range(0, tiling.classes):
                            t_cl = g_c0.next()
                            pl.load(t_cl, k0, [b, j, 0])
                            _compress_plane(t_cl, t_obj, t_out, cols_g, tiling.obj_thr)
                            pl.set_validshape(t_out, [1, cnt_g])
                            pl.store(ws_scr, t_out, [0, (g * nc_ + 1 + j) * CAP])
            for a in pl.range(0, ANCHOR_CAP):
                if a < tiling.boxes:
                    g = tiling.boxes + a
                    # 本组候选数(计数 pass 已落 ws_cnt): 为 0 时本组所有平面都无有效候选,
                    # 直接跳过压缩与写回; 否则只写 [0,cnt) 前缀, 不再整行拷贝 CAP。
                    cnt_g = pl.min(pl.astype(pl.getval(ws_cnt, g), pl.DT_INT32), CAP)
                    cols_g = pl.astype(pl.getval(ws_cnt, 12 + g), pl.DT_INT32)
                    if cnt_g > 0 and cols_g > 0:
                        t_obj = g_obj.next()
                        pl.load(t_obj, o1, [b, a, 0])
                        t_out = g_out.next()
                        _compress_plane(t_obj, t_obj, t_out, cols_g, tiling.obj_thr)
                        pl.set_validshape(t_out, [1, cnt_g])
                        pl.store(ws_scr, t_out, [0, (g * nc_ + 0) * CAP])
                        for j in pl.range(0, tiling.classes):
                            t_cl = g_c0.next()
                            pl.load(t_cl, k1, [b, j, 0])
                            _compress_plane(t_cl, t_obj, t_out, cols_g, tiling.obj_thr)
                            pl.set_validshape(t_out, [1, cnt_g])
                            pl.store(ws_scr, t_out, [0, (g * nc_ + 1 + j) * CAP])
            for a in pl.range(0, ANCHOR_CAP):
                if a < tiling.boxes:
                    g = 2 * tiling.boxes + a
                    # 本组候选数(计数 pass 已落 ws_cnt): 为 0 时本组所有平面都无有效候选,
                    # 直接跳过压缩与写回; 否则只写 [0,cnt) 前缀, 不再整行拷贝 CAP。
                    cnt_g = pl.min(pl.astype(pl.getval(ws_cnt, g), pl.DT_INT32), CAP)
                    cols_g = pl.astype(pl.getval(ws_cnt, 12 + g), pl.DT_INT32)
                    if cnt_g > 0 and cols_g > 0:
                        t_obj = g_obj.next()
                        pl.load(t_obj, o2, [b, a, 0])
                        t_out = g_out.next()
                        _compress_plane(t_obj, t_obj, t_out, cols_g, tiling.obj_thr)
                        pl.set_validshape(t_out, [1, cnt_g])
                        pl.store(ws_scr, t_out, [0, (g * nc_ + 0) * CAP])
                        for j in pl.range(0, tiling.classes):
                            t_cl = g_c0.next()
                            pl.load(t_cl, k2, [b, j, 0])
                            _compress_plane(t_cl, t_obj, t_out, cols_g, tiling.obj_thr)
                            pl.set_validshape(t_out, [1, cnt_g])
                            pl.store(ws_scr, t_out, [0, (g * nc_ + 1 + j) * CAP])
            # ---- 坐标拼接行 VF 中转(4 平面整行 load->store) ----
            # 后续 SIMT launch 读取中转副本, 避免直接读 SIMT 标量写的拼接行。
            for p in pl.range(0, 4):
                t_rl = g_relay.next()
                pl.load(t_rl, ws_cbox, [0, p * CAP])
                pl.store(ws_cbox2, t_rl, [0, p * CAP])
            # ---- 组间拼接: scratch -> SIMT 读, 写拼接行 ----
            # ws_scr 由本 launch 的 VF store(MTE3) 写入、由后续 SIMT launch 标量读取,
            # 跨单元读前须 dsb+dcci, 否则可能读到上一用例残留在 cache 的旧行。
            # SIMT launch 进出均以 bar_all 排空, 不依赖 pipe event 对。
            pl.system.bar_all()
            pl.system.dsb()
            pl.system.dcci(ws_scr)
            # 坐标拼接已在 _decode_concat 内完成, 此处仅做 obj/cls 前缀拷贝 + 尾部清零。
            _concat_flat[THREADS](
                ws_scr, ws_flat, ws_cnt, np_, NSCALE * tiling.boxes, tiling.post_cap
            )
            pl.system.bar_all()
            pl.system.dsb()
            pl.system.dcci(ws_flat)
        # ---- 排序索引预填 + 类循环(得分+稳定排序+贪心) ----
        # 排序键 f32: 记录布局 [value_f32(4B), index_u32(4B)], sort32/mrgsort 块长按 f32 元素计。
        # _score_build 预先写入全类 score 行, 排序循环内为纯 VF/Greedy。
        tt_cap32 = pl.TileType(
            shape=[1, CAP], dtype=FP32, target_memory=pl.MemorySpace.Vec
        )
        tt_rec32 = pl.TileType(
            shape=[1, 2048], dtype=FP32, target_memory=pl.MemorySpace.Vec
        )
        tt_half32 = pl.TileType(
            shape=[1, 1024], dtype=FP32, target_memory=pl.MemorySpace.Vec
        )
        tt_idx = pl.TileType(
            shape=[1, CAP], dtype=UINT32, target_memory=pl.MemorySpace.Vec
        )
        # 排序段布局:
        #   t_sco/t_src [1,1024]f32 @0x1000/0x2000; t_idx2 u32 @0x3000;
        #   g_ra/g_rb/g_rc/g_tmp [1,2048]f32 @0x4000/0x6000/0x8000/0xA000;
        #   g_lo/g_hi [1,1024]f32 @0x8000/0x9000(t_rc 两半记录视图, 512 记录/半)。
        g_sc = pl.make_tile_group(type=tt_cap32, addrs=[0x1000], mutex_ids=[0])
        g_src = pl.make_tile_group(type=tt_cap32, addrs=[0x2000], mutex_ids=[0])
        g_idxt = pl.make_tile_group(type=tt_idx, addrs=[0x3000], mutex_ids=[0])
        g_ra = pl.make_tile_group(type=tt_rec32, addrs=[0x4000], mutex_ids=[0])
        g_rb = pl.make_tile_group(type=tt_rec32, addrs=[0x6000], mutex_ids=[0])
        g_rc = pl.make_tile_group(type=tt_rec32, addrs=[0x8000], mutex_ids=[0])
        g_tmp = pl.make_tile_group(type=tt_rec32, addrs=[0xA000], mutex_ids=[0])
        g_lo = pl.make_tile_group(type=tt_half32, addrs=[0x8000], mutex_ids=[0])
        g_hi = pl.make_tile_group(type=tt_half32, addrs=[0x9000], mutex_ids=[0])
        with pl.section_vector():
            if tiling.post_cap == 1:
                # post=1: 逐类扫描到首个命中类即停止, 免去全类排序/得分行
                pl.system.bar_all()
                pl.system.dsb()
                pl.system.dcci(ws_flat)
                pl.system.dcci(ws_cbox2)
                _top1_output[THREADS](
                    ws_flat,
                    ws_cbox2,
                    ws_chunk,
                    ws_cnt,
                    out_v,
                    outn_v,
                    tiling.classes,
                    tiling.score_thr,
                    tiling.post_cap,
                )
                pl.system.bar_all()
                pl.system.dsb()
                pl.system.dcci(out_v)
                pl.system.dcci(outn_v)
            else:
                t_idxf = g_idxt.next()
                _fill_idx(t_idxf)
                pl.store(ws_idx, t_idxf, [0, 0])
                # ---- 得分构建: 全类一次落盘, score 段按类分域, 跨迭代无共享地址 ----
                _score_build[THREADS](
                    ws_flat,
                    ws_score32,
                    ws_cnt,
                    NSCALE * tiling.boxes,
                    tiling.classes,
                    tiling.score_thr,
                )
                # ws_score32/ws_idx 由 SIMT 标量写、由后续 VF 行载(MTE2/DMA)读,
                # 跨单元读前须 bar_all + dsb+dcci, 否则可能读到上一用例残留在 cache 的旧行。
                pl.system.bar_all()
                pl.system.dsb()
                pl.system.dcci(ws_score32)
                pl.system.dcci(ws_idx)
                for j in pl.range(0, tiling.classes):
                    t_sco = g_sc.next()
                    pl.load(t_sco, ws_score32, [0, j * CAP])
                    t_src = g_src.next()
                    _copy_row(t_sco, t_src)
                    t_idx2 = g_idxt.next()
                    pl.load(t_idx2, ws_idx, [0, 0])
                    t_ra = g_ra.next()
                    t_rb = g_rb.next()
                    t_rc = g_rc.next()
                    t_tmp = g_tmp.next()
                    t_lo = g_lo.next()
                    t_hi = g_hi.next()
                    pl.sort32(t_ra, t_src, t_idx2)
                    pl.mrgsort(t_rb, t_ra, block_len=64)
                    pl.mrgsort(t_rc, t_rb, block_len=256)
                    pl.mrgsort2(t_lo, t_hi, t_ra, t_tmp)
                    pl.store(ws_rec32f, t_ra, [0, j * 2048])
                # ws_rec32f/ws_cbox2 由 VF store(MTE3) 写入、由后续 SIMT launch 标量读取,
                # 跨单元读前须 bar_all + dsb+dcci, 否则可能读到上一用例残留在 cache 的旧行。
                # 全部类记录落盘后一次同步, 再由单次 SIMT launch 串行贪心(total_i 跨类只在寄存器内累计)。
                pl.system.bar_all()
                pl.system.dsb()
                pl.system.dcci(ws_rec32f)
                pl.system.dcci(ws_cbox2)
                _greedy_all[THREADS](
                    ws_rec32f,
                    ws_rec32,
                    ws_cbox2,
                    ws_kbox,
                    out_v,
                    outn_v,
                    tiling.classes,
                    tiling.pre_cap,
                    tiling.post_cap,
                    tiling.score_thr,
                    tiling.iou_thr,
                    n_cand_i,
                )
                # 最终输出写后 dsb+dcci, 使对 kernel 外(host/GE 图通路)可见。
                # 贪心为 SIMT launch, 须先 bar_all 等其执行完。
                pl.system.bar_all()
                pl.system.dsb()
                pl.system.dcci(out_v)
                pl.system.dcci(outn_v)
