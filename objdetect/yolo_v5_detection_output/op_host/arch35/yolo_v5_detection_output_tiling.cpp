/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file yolo_v5_detection_output_tiling.cpp
 * \brief YoloV5DetectionOutput 算子的tiling实现（PyPTO kernel host 侧）
 */

#include <cmath>
#include <cstdint>
#include <cstring>

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
#include "YoloV5DetectionOutputTilingKey_tilingkey.h"
#include "YoloV5DetectionOutputTiling_tiling.h"

namespace optiling {

// PyPTO 生成的 Tiling 不是 TilingDef 派生, 故按 add_example_pypto 先例定义字段/顺序一致的
// 镜像类; 必须与 op_kernel/yolo_v5_detection_output.py 中同名 dataclass 同步。
BEGIN_TILING_DATA_DEF(YoloV5DetectionOutputTilingData)
TILING_DATA_FIELD_DEF(int64_t, batch)
TILING_DATA_FIELD_DEF(int64_t, h0)
TILING_DATA_FIELD_DEF(int64_t, w0)
TILING_DATA_FIELD_DEF(int64_t, h1)
TILING_DATA_FIELD_DEF(int64_t, w1)
TILING_DATA_FIELD_DEF(int64_t, h2)
TILING_DATA_FIELD_DEF(int64_t, w2)
TILING_DATA_FIELD_DEF(int64_t, boxes)
TILING_DATA_FIELD_DEF(int64_t, classes)
TILING_DATA_FIELD_DEF(int64_t, s0)
TILING_DATA_FIELD_DEF(int64_t, s1)
TILING_DATA_FIELD_DEF(int64_t, s2)
TILING_DATA_FIELD_DEF(int64_t, pre_cap)
TILING_DATA_FIELD_DEF(int64_t, post_cap)
TILING_DATA_FIELD_DEF(int64_t, n_plane)
TILING_DATA_FIELD_DEF(int64_t, ws_batch)
TILING_DATA_FIELD_DEF(float, obj_thr)
TILING_DATA_FIELD_DEF(float, score_thr)
TILING_DATA_FIELD_DEF(float, iou_thr)
TILING_DATA_FIELD_DEF(float, alpha)
TILING_DATA_FIELD_DEF(float, f0)
TILING_DATA_FIELD_DEF(float, f1)
TILING_DATA_FIELD_DEF(float, f2)
TILING_DATA_FIELD_DEF(float, f3)
TILING_DATA_FIELD_DEF(float, f4)
TILING_DATA_FIELD_DEF(float, f5)
TILING_DATA_FIELD_DEF(float, f6)
TILING_DATA_FIELD_DEF(float, f7)
TILING_DATA_FIELD_DEF(float, f8)
TILING_DATA_FIELD_DEF(float, f9)
TILING_DATA_FIELD_DEF(float, f10)
TILING_DATA_FIELD_DEF(float, f11)
TILING_DATA_FIELD_DEF(float, f12)
TILING_DATA_FIELD_DEF(float, f13)
TILING_DATA_FIELD_DEF(float, f14)
TILING_DATA_FIELD_DEF(float, f15)
TILING_DATA_FIELD_DEF(float, f16)
TILING_DATA_FIELD_DEF(float, f17)
TILING_DATA_FIELD_DEF(float, f18)
TILING_DATA_FIELD_DEF(float, f19)
TILING_DATA_FIELD_DEF(float, f20)
TILING_DATA_FIELD_DEF(float, f21)
TILING_DATA_FIELD_DEF(float, f22)
TILING_DATA_FIELD_DEF(float, f23)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(YoloV5DetectionOutput, YoloV5DetectionOutputTilingData)

// kernel 侧常量(op_kernel/yolo_v5_detection_output.py 同名常量镜像)
constexpr int64_t NSCALE = 3;
constexpr int64_t ANCHOR_CAP = 4; // 每尺度锚框静态展开上限
constexpr int64_t SEGW = 8192;
constexpr int64_t CAP = 1024;
constexpr int64_t BIAS_CAP = 24; // 3 尺度 x boxes x (bw,bh) 槽上限
constexpr int64_t NPLANES_FIXED = 5;
constexpr int64_t N_INPUT = 10; // 动态输入 x 的张量数(K=3 实例)

// workspace 布局(字节; 与 kernel OFF_* 常量一致)
constexpr int64_t OFF_CNT = 0;
constexpr int64_t OFF_OFF = 128;
constexpr int64_t OFF_UNIF = 512;  // 8 x 128B 均匀 tile -> [512,1536); [1536,2048) 为 kernel 解码参数表
constexpr int64_t OFF_GRID = 2048; // 3 x 2 x SEGW x 2B
constexpr int64_t OFF_CBOX_B = OFF_GRID + NSCALE * 2 * SEGW * 2;               // 4 x CAP x 4B 坐标拼接行(f32)
constexpr int64_t OFF_SEL_B = OFF_CBOX_B + 4 * CAP * 4;                        // 段计数/段前缀暂存(f32)
constexpr int64_t OFF_DEC_B = OFF_SEL_B + NSCALE * ANCHOR_CAP * SEGW * 2;      // 12 x 4 x SEGW x 4B 解码 scratch(f32)
constexpr int64_t OFF_FLAT_B = OFF_DEC_B + NSCALE * ANCHOR_CAP * 4 * SEGW * 4; // (1+classes) x CAP x 2B 拼接行

// elemBytes: 输入派生平面(压缩暂存/拼接行/输入暂存段)的元素宽度, fp16=2 / fp32=4;
// 计数/解码/得分/排序内部平面恒为 f32, 与元素宽度无关。
static int64_t WsBatchBytes(int64_t classes, int64_t boxes, int64_t s0, int64_t s1, int64_t s2, int64_t elemBytes)
{
    const int64_t nPlane = NPLANES_FIXED + classes;
    const int64_t ncPlane = nPlane - 4; // obj + classes 平面数
    const int64_t groups = NSCALE * boxes;
    const int64_t offScr = OFF_FLAT_B + ncPlane * CAP * elemBytes;        // groups x ncPlane x CAP 压缩暂存
    const int64_t offScore = offScr + groups * ncPlane * CAP * elemBytes; // score 行 f32(classes x CAP x 4B)
    const int64_t offRecs = offScore + classes * CAP * 4;                 // per-class 记录段(classes x 8192B)
    const int64_t offRec = offRecs + classes * 4096 * 2;
    const int64_t offIdx = offRec + 4096 * 2;
    // 每 batch 输入暂存段(io dtype, 与 kernel _off_cpy_c_b/_off_cpy_o_b 同步):
    // coord boxes*4 x (s0+s1+s2) + obj boxes x (s0+s1+s2)
    const int64_t offCpyC = offIdx + CAP * 4;
    const int64_t offCpyO = offCpyC + boxes * 4 * (s0 + s1 + s2) * elemBytes;
    const int64_t raw = offCpyO + boxes * (s0 + s1 + s2) * elemBytes;
    // ws_batch 必须按 512B 向上对齐: 输入暂存段使 raw 仅 4B 对齐, boxes*(s0+s1+s2) 为奇数时
    // raw mod 4 = 2, 导致 batch>=1 的 workspace 基址 2 字节偏置, kernel 在其上建立的 f32 视图
    // (ws_par/cbox/解码 scratch) 未按 4B 对齐, AIV 触发 VECTOR_CORE_EXCEPTION。
    constexpr int64_t WS_ALIGN = 512;
    return (raw + WS_ALIGN - 1) / WS_ALIGN * WS_ALIGN;
}

struct YoloV5DetectionOutputCompileInfo {};

static int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// fp16 位型 -> 非负 f32(仅用到位型 0x0000~0x7C00)。
static float HalfBitsToFloat(uint32_t halfBits)
{
    const uint32_t expField = (halfBits >> 10) & 0x1FU;
    const uint32_t mant = halfBits & 0x3FFU;
    if (expField == 0U) {
        return std::ldexp(static_cast<float>(mant), -24); // 次正规: mant * 2^-24
    }
    return std::ldexp(static_cast<float>(0x400U | mant), static_cast<int32_t>(expField) - 25);
}

// 下取整到 fp16: 返回 ≤ v 的最大 fp16 可表示值(值域 [0,1], 尾数截断即下取整)。
// 用途: obj 谓词在压缩通路为 fp16 域比较, 在计数/解码通路为 f32 域比较;
// 取 t' = floor_fp16(t) 后任意 fp16 取值 o 满足 (o > t') == (o > t),
// 三条通路与参考实现 "obj(f32) > obj_threshold(f32)" 的选点集合一致。
static float FloorToFp16(float v)
{
    if (!(v > 0.0f)) {
        return 0.0f;
    }
    uint32_t fbits = 0U;
    std::memcpy(&fbits, &v, sizeof(fbits));
    const int32_t expField = static_cast<int32_t>((fbits >> 23) & 0xFFU);
    const uint32_t mant = fbits & 0x7FFFFFU;
    uint32_t halfBits = 0U;
    if (expField == 0xFF) {
        return v; // inf/nan, 属性域校验后不可达
    }
    if (expField != 0) {
        const int32_t e = expField - 127 + 15; // fp16 指数
        if (e <= 0) {
            // fp16 次正规: floor(v / 2^-24) = (0x800000|mant) >> (14 - e)
            const int32_t shift = 14 - e;
            halfBits = (shift >= 32) ? 0U : ((0x800000U | mant) >> shift);
        } else if (e >= 31) {
            halfBits = 0x7C00U;
        } else {
            halfBits = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
        }
    }
    return HalfBitsToFloat(halfBits);
}

/*!
 * \brief 读取第 idx 张动态输入的 shape 并校验 rank
 */
static ge::graphStatus GetInputShape(gert::TilingContext* context, size_t idx, size_t expectRank, const char* roleName,
                                     const gert::Shape*& outShape)
{
    const char* opName = context->GetNodeName();
    auto desc = context->GetInputShape(idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    outShape = &(desc->GetStorageShape());
    OP_CHECK_IF(
        outShape->GetDimNum() != expectRank,
        OP_LOGE(opName, "input %zu (%s) dim = %zu, should be %zu", idx, roleName, outShape->GetDimNum(), expectRank),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus YoloV5DetectionOutputTilingFunc(gert::TilingContext* context)
{
    const char* opName = context->GetNodeName();
    OP_LOGD(opName, "Enter YoloV5DetectionOutputTilingFunc");

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // ---- 属性读取(序与 def 声明一致) ----
    const size_t A_BIASES = 0, A_BOXES = 1, A_COORDS = 2, A_CLASSES = 3, A_RELATIVE = 4, A_OBJ_THR = 5, A_POST_TOPN = 6,
                 A_SCORE_THR = 7, A_IOU_THR = 8, A_PRE_TOPN = 9, A_N = 10, A_RESIZE = 11, A_OUT_DIM = 12, A_ALPHA = 13;
    // biases 为必填, GetListFloat 返回 TypedContinuousVector<float>*。
    const gert::TypedContinuousVector<float>* biasesVec = attrs->GetListFloat(A_BIASES);
    OP_CHECK_IF(biasesVec == nullptr || biasesVec->GetSize() == 0, OP_LOGE(opName, "biases is required"),
                return ge::GRAPH_FAILED);
    const int64_t biasesLen = static_cast<int64_t>(biasesVec->GetSize());
    const float* biasesPtr = biasesVec->GetData();
    const int64_t* boxesPtr = attrs->GetInt(A_BOXES);
    const int64_t* coordsPtr = attrs->GetInt(A_COORDS);
    const int64_t* classesPtr = attrs->GetInt(A_CLASSES);
    const bool* relativePtr = attrs->GetBool(A_RELATIVE);
    const float* objThrPtr = attrs->GetFloat(A_OBJ_THR);
    const int64_t* postTopnPtr = attrs->GetInt(A_POST_TOPN);
    const float* scoreThrPtr = attrs->GetFloat(A_SCORE_THR);
    const float* iouThrPtr = attrs->GetFloat(A_IOU_THR);
    const int64_t* preTopnPtr = attrs->GetInt(A_PRE_TOPN);
    const int64_t* nPtr = attrs->GetInt(A_N);
    const bool* resizePtr = attrs->GetBool(A_RESIZE);
    const int64_t* outDimPtr = attrs->GetInt(A_OUT_DIM);
    const float* alphaPtr = attrs->GetFloat(A_ALPHA);

    const int64_t boxes = (boxesPtr != nullptr) ? *boxesPtr : 3;
    const int64_t coords = (coordsPtr != nullptr) ? *coordsPtr : 4;
    const int64_t classes = (classesPtr != nullptr) ? *classesPtr : 80;
    const bool relative = (relativePtr != nullptr) ? *relativePtr : true;
    const float objThr = (objThrPtr != nullptr) ? *objThrPtr : 0.5f;
    const int64_t postTopn = (postTopnPtr != nullptr) ? *postTopnPtr : 512;
    const float scoreThr = (scoreThrPtr != nullptr) ? *scoreThrPtr : 0.5f;
    const float iouThr = (iouThrPtr != nullptr) ? *iouThrPtr : 0.45f;
    const int64_t preTopn = (preTopnPtr != nullptr) ? *preTopnPtr : 512;
    const int64_t n = (nPtr != nullptr) ? *nPtr : 10;
    const bool resize = (resizePtr != nullptr) ? *resizePtr : false;
    const int64_t outDim = (outDimPtr != nullptr) ? *outDimPtr : 3;
    const float alpha = (alphaPtr != nullptr) ? *alphaPtr : 2.0f;

    // ---- 校验属性域(对齐 spec boundary 错误路径) ----
    OP_CHECK_IF(coords != 4, OP_LOGE(opName, "coords = %ld, must be 4", coords), return ge::GRAPH_FAILED);
    OP_CHECK_IF((n - 1) % 3 != 0, OP_LOGE(opName, "N = %ld, (N-1) must be divisible by 3 (N=3K+1)", n),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(n != N_INPUT,
                OP_LOGE(opName, "N = %ld unsupported: kernel implements the default K=3 instance (N=10)", n),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(boxes < 1 || boxes > ANCHOR_CAP,
                OP_LOGE(opName, "boxes = %ld, should be in [1, %ld]", boxes, ANCHOR_CAP), return ge::GRAPH_FAILED);
    OP_CHECK_IF(classes < 1 || classes > 80, OP_LOGE(opName, "classes = %ld, should be in [1, 80]", classes),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(biasesLen != 2 * boxes * NSCALE,
                OP_LOGE(opName, "biases len = %ld, should equal 2*boxes*K = %ld", biasesLen, 2 * boxes * NSCALE),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(2 * boxes * NSCALE > BIAS_CAP,
                OP_LOGE(opName, "biases len = %ld exceeds tiling slot cap %ld", biasesLen, BIAS_CAP),
                return ge::GRAPH_FAILED);
    for (int64_t i = 0; i < biasesLen; i++) {
        OP_CHECK_IF(biasesPtr[i] <= 0.0f, OP_LOGE(opName, "biases[%ld] = %f, must be > 0", i, biasesPtr[i]),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(preTopn < 1 || preTopn > CAP,
                OP_LOGE(opName, "pre_nms_topn = %ld, should be in [1, %ld]", preTopn, CAP), return ge::GRAPH_FAILED);
    OP_CHECK_IF(postTopn < 1 || postTopn > CAP,
                OP_LOGE(opName, "post_nms_topn = %ld, should be in [1, %ld]", postTopn, CAP), return ge::GRAPH_FAILED);
    OP_CHECK_IF(objThr < 0.0f || objThr > 1.0f, OP_LOGE(opName, "obj_threshold = %f, should be in [0, 1]", objThr),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(scoreThr < 0.0f || scoreThr > 1.0f,
                OP_LOGE(opName, "score_threshold = %f, should be in [0, 1]", scoreThr), return ge::GRAPH_FAILED);
    OP_CHECK_IF(iouThr < 0.0f || iouThr > 1.0f, OP_LOGE(opName, "iou_threshold = %f, should be in [0, 1]", iouThr),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(alpha <= 0.0f, OP_LOGE(opName, "alpha = %f, must be > 0", alpha), return ge::GRAPH_FAILED);
    OP_CHECK_IF(outDim != 2 && outDim != 3, OP_LOGE(opName, "out_box_dim = %ld, should be 2 or 3", outDim),
                return ge::GRAPH_FAILED);

    // ---- 校验输入 shape / dtype ----
    const gert::Shape* coordShape[NSCALE] = {nullptr, nullptr, nullptr};
    const gert::Shape* objShape[NSCALE] = {nullptr, nullptr, nullptr};
    const gert::Shape* clsShape[NSCALE] = {nullptr, nullptr, nullptr};
    int64_t h[NSCALE] = {0, 0, 0};
    int64_t w[NSCALE] = {0, 0, 0};
    int64_t s[NSCALE] = {0, 0, 0};
    for (int64_t i = 0; i < NSCALE; i++) {
        auto st = GetInputShape(context, static_cast<size_t>(i), 3, "coord_data", coordShape[i]);
        OP_CHECK_IF(st != ge::GRAPH_SUCCESS, OP_LOGE(opName, "get coord_data[%ld] shape failed", i),
                    return ge::GRAPH_FAILED);
        st = GetInputShape(context, static_cast<size_t>(NSCALE + i), 4, "obj_prob", objShape[i]);
        OP_CHECK_IF(st != ge::GRAPH_SUCCESS, OP_LOGE(opName, "get obj_prob[%ld] shape failed", i),
                    return ge::GRAPH_FAILED);
        st = GetInputShape(context, static_cast<size_t>(2 * NSCALE + i), 4, "classes_prob", clsShape[i]);
        OP_CHECK_IF(st != ge::GRAPH_SUCCESS, OP_LOGE(opName, "get classes_prob[%ld] shape failed", i),
                    return ge::GRAPH_FAILED);
    }
    const gert::Shape* imgInfoShape = nullptr;
    OP_CHECK_IF(GetInputShape(context, 9, 2, "img_info", imgInfoShape) != ge::GRAPH_SUCCESS,
                OP_LOGE(opName, "get img_info shape failed"), return ge::GRAPH_FAILED);
    const int64_t batch = imgInfoShape->GetDim(0);
    OP_CHECK_IF(imgInfoShape->GetDim(1) != 4,
                OP_LOGE(opName, "img_info dim1 = %ld, should be 4", imgInfoShape->GetDim(1)), return ge::GRAPH_FAILED);
    OP_CHECK_IF(batch < 0, OP_LOGE(opName, "batch = %ld, should be >= 0", batch), return ge::GRAPH_FAILED);

    for (int64_t i = 0; i < NSCALE; i++) {
        h[i] = objShape[i]->GetDim(2);
        w[i] = objShape[i]->GetDim(3);
        OP_CHECK_IF(h[i] <= 0 || w[i] <= 0,
                    OP_LOGE(opName, "scale %ld: h = %ld, w = %ld, should be > 0", i, h[i], w[i]),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(h[i] > SEGW || w[i] > SEGW,
                    OP_LOGE(opName, "scale %ld: h = %ld, w = %ld, should not exceed %ld", i, h[i], w[i], SEGW),
                    return ge::GRAPH_FAILED);
        s[i] = h[i] * w[i];
        OP_CHECK_IF(s[i] < 16, OP_LOGE(opName, "scale %ld: h*w = %ld < 16 (32B align)", i, s[i]),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(s[i] > SEGW, OP_LOGE(opName, "scale %ld: h*w = %ld exceeds kernel plane width %ld", i, s[i], SEGW),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(coordShape[i]->GetDim(1) != boxes * coords,
                    OP_LOGE(opName, "scale %ld: coord ch = %ld, should equal boxes*4 = %ld", i,
                            coordShape[i]->GetDim(1), boxes * coords),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(coordShape[i]->GetDim(2) != s[i],
                    OP_LOGE(opName, "scale %ld: coord spatial = %ld, should equal h*w = %ld", i,
                            coordShape[i]->GetDim(2), s[i]),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            clsShape[i]->GetDim(1) != classes,
            OP_LOGE(opName, "scale %ld: cls ch = %ld, should equal classes = %ld", i, clsShape[i]->GetDim(1), classes),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(clsShape[i]->GetDim(2) != h[i] || clsShape[i]->GetDim(3) != w[i],
                    OP_LOGE(opName, "scale %ld: cls spatial mismatch with obj", i), return ge::GRAPH_FAILED);
    }
    // 组间 batch 一致
    for (int64_t i = 0; i < 3 * NSCALE; i++) {
        const gert::Shape* shp = (i < NSCALE)     ? coordShape[i] :
                                 (i < 2 * NSCALE) ? objShape[i - NSCALE] :
                                                    clsShape[i - 2 * NSCALE];
        OP_CHECK_IF(
            shp->GetDim(0) != batch,
            OP_LOGE(opName, "input %ld batch = %ld, img_info batch = %ld (must match)", i, shp->GetDim(0), batch),
            return ge::GRAPH_FAILED);
    }
    // dtype: 全部输入须同 dtype, 且为原型声明的 float16 / float32;
    // box_out 与输入同 dtype(box_out_num 恒 int32)。
    ge::DataType ioDtype = ge::DT_FLOAT16;
    for (size_t i = 0; i < static_cast<size_t>(N_INPUT); i++) {
        auto desc = context->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        const ge::DataType dt = desc->GetDataType();
        OP_CHECK_IF(dt != ge::DT_FLOAT16 && dt != ge::DT_FLOAT,
                    OP_LOGE(opName, "input %zu dtype = %d, must be float16 or float32", i, static_cast<int32_t>(dt)),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(i > 0 && dt != ioDtype,
                    OP_LOGE(opName, "input %zu dtype = %d differs from input 0 dtype = %d (must be uniform)", i,
                            static_cast<int32_t>(dt), static_cast<int32_t>(ioDtype)),
                    return ge::GRAPH_FAILED);
        ioDtype = dt;
    }
    auto outDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outDesc);
    OP_CHECK_IF(outDesc->GetDataType() != ioDtype,
                OP_LOGE(opName, "box_out dtype = %d differs from input dtype = %d",
                        static_cast<int32_t>(outDesc->GetDataType()), static_cast<int32_t>(ioDtype)),
                return ge::GRAPH_FAILED);
    const int64_t elemBytes = (ioDtype == ge::DT_FLOAT) ? 4 : 2;

    // ---- workspace / tiling 填充 ----
    const int64_t wsBatch = WsBatchBytes(classes, boxes, s[0], s[1], s[2], elemBytes);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(batch) * static_cast<size_t>(wsBatch);

    // TilingData 布局来自 PyPTO 生成头(文件头显式 include)
    YoloV5DetectionOutputTiling* tilingData = context->GetTilingData<YoloV5DetectionOutputTiling>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->batch = batch;
    tilingData->h0 = h[0];
    tilingData->w0 = w[0];
    tilingData->h1 = h[1];
    tilingData->w1 = w[1];
    tilingData->h2 = h[2];
    tilingData->w2 = w[2];
    tilingData->boxes = boxes;
    tilingData->classes = classes;
    tilingData->s0 = s[0];
    tilingData->s1 = s[1];
    tilingData->s2 = s[2];
    tilingData->pre_cap = std::min(preTopn, CAP);
    tilingData->post_cap = std::min(postTopn, CAP);
    tilingData->n_plane = NPLANES_FIXED + classes;
    tilingData->ws_batch = wsBatch;
    // fp16 实例: 压缩通路用 fp16 域谓词, 计数/解码通路用 f32 域谓词; 统一下取整到 fp16
    // 保证三处选点集合相同, 且与参考实现 "obj(f32) > obj_threshold(f32)" 等价。
    // fp32 实例: 三处均为 f32 域谓词, 直接用原阈值。
    tilingData->obj_thr = (ioDtype == ge::DT_FLOAT16) ? FloorToFp16(objThr) : objThr;
    tilingData->score_thr = scoreThr;
    tilingData->iou_thr = iouThr;
    tilingData->alpha = alpha;
    // biases 预排到固定槽 2*(boxes*i+a) = (bw, bh); boxes<=4 时最大槽 2*(boxes*K)-1 <= 23
    float* fslots[BIAS_CAP] = {&tilingData->f0,  &tilingData->f1,  &tilingData->f2,  &tilingData->f3,  &tilingData->f4,
                               &tilingData->f5,  &tilingData->f6,  &tilingData->f7,  &tilingData->f8,  &tilingData->f9,
                               &tilingData->f10, &tilingData->f11, &tilingData->f12, &tilingData->f13, &tilingData->f14,
                               &tilingData->f15, &tilingData->f16, &tilingData->f17, &tilingData->f18, &tilingData->f19,
                               &tilingData->f20, &tilingData->f21, &tilingData->f22, &tilingData->f23};
    for (int64_t slot = 0; slot < BIAS_CAP; slot++) {
        *fslots[slot] = 1.0f; // 未用槽位填 1(kernel 按 g=i*boxes+a 索引取用)
    }
    for (int64_t i = 0; i < NSCALE; i++) {
        for (int64_t a = 0; a < boxes; a++) {
            const int64_t slot = 2 * (boxes * i + a);
            *fslots[slot] = biasesPtr[2 * boxes * i + 2 * a];         // bw
            *fslots[slot + 1] = biasesPtr[2 * boxes * i + 2 * a + 1]; // bh
        }
    }

    // ---- blockDim / tiling key ----
    context->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(batch, 1))); // 每 batch 一个 block
    // TilingKey: bit0=Relative, bit1=ResizeDirect; 按字段声明序传值
    context->SetTilingKey(
        GET_TPL_TILING_KEY(static_cast<uint64_t>(relative ? 1 : 0), static_cast<uint64_t>(resize ? 1 : 0)));

    OP_LOGD(opName, "Exit YoloV5DetectionOutputTilingFunc: batch=%ld classes=%ld ws=%zu", batch, classes,
            currentWorkspace[0]);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForYoloV5DetectionOutput([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(YoloV5DetectionOutput)
    .Tiling(YoloV5DetectionOutputTilingFunc)
    .TilingParse<YoloV5DetectionOutputCompileInfo>(TilingParseForYoloV5DetectionOutput);
} // namespace optiling
