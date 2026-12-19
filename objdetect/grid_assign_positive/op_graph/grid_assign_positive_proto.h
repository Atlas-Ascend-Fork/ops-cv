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
 * \file grid_assign_positive_proto.h
 * \brief GridAssignPositive 算子原型（图模式 REG_OP），与 op_host/grid_assign_positive_def.cpp 的 OpDef 保持同一接口
 */

#ifndef OPS_OP_PROTO_INC_GRIDASSIGNPOSITIVE_H_
#define OPS_OP_PROTO_INC_GRIDASSIGNPOSITIVE_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief 为 anchor 分配正样本 GT 索引：先按正样本 IoU 阈值完成 Step 3 阈值分配，再按 GT 兜底规则完成 Step 4。 \n

 *@par Inputs:
 *Eight inputs, including:
 *@li assigned_gt_inds: A ND Tensor. Must be one of the following types: float16, float32. Shape (n, ).
 *  Initial assignment state: -1 means ignored and 0 means negative. The output follows its shape and dtype.
 *@li overlaps: A ND Tensor. Must be one of the following types: float16, float32. Shape (k, n).
 *  IoU between ground truths and anchors; axis 0 is the ground-truth axis k and axis 1 is the anchor axis n.
 *@li box_responsible_flags: A ND Tensor. Must be one of the following types: uint8. Shape (n, ).
 *  Flag that indicates whether the anchor is responsible for being assigned to a ground truth (0 or 1).
 *@li max_overlaps: A ND Tensor. Must be one of the following types: float16, float32. Shape (n, ).
 *  overlaps.max(axis=0).
 *@li argmax_overlaps: A ND Tensor. Must be one of the following types: int32. Shape (n, ).
 *  overlaps.argmax(axis=0), with values in [0, k).
 *@li gt_max_overlaps: A ND Tensor. Must be one of the following types: float16, float32. Shape (k, ).
 *  overlaps.max(axis=1).
 *@li gt_argmax_overlaps: A ND Tensor. Must be one of the following types: int32. Shape (k, ).
 *  overlaps.argmax(axis=1), with values in [0, n).
 *@li num_gts: A ND Tensor. Must be one of the following types: int32. Shape (1, ).
 *  Real number of ground truths. \n

 *@par Attributes:
 *@li pos_iou_thr: Required attribute of type Float. Positive-sample IoU threshold; anchors with max_overlaps strictly
 *  greater than pos_iou_thr are considered positive.
 *@li min_pos_iou: Required attribute of type Float. Minimum IoU for a ground truth to take part in the Step 4 fallback;
 *  only ground truths with gt_max_overlaps strictly greater than min_pos_iou take part.
 *@li gt_max_assign_all: Required attribute of type Bool. Mode switch of Step 4: true assigns every responsible anchor
 *  whose IoU equals the maximum IoU of the ground truth; false only assigns the anchor at gt_argmax_overlaps. \n

 *@par Outputs:
 * assigned_gt_inds_pos: A ND Tensor. Must be one of the following types: float16, float32. Shape (n, ).
 *  The assigned ground truth index for each anchor: a positive integer 1..k, 0 for negative, or -1 for ignored. \n

 *@par Third-party framework compatibility
 *Compatible with the mmdetection GridAssigner (Step 3 / Step 4).
 */
#ifndef OPS_PROTO_DEF_GRIDASSIGNPOSITIVE
#define OPS_PROTO_DEF_GRIDASSIGNPOSITIVE
REG_OP(GridAssignPositive)
    .INPUT(assigned_gt_inds, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(overlaps, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(box_responsible_flags, TensorType({DT_UINT8}))
    .INPUT(max_overlaps, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(argmax_overlaps, TensorType({DT_INT32}))
    .INPUT(gt_max_overlaps, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(gt_argmax_overlaps, TensorType({DT_INT32}))
    .INPUT(num_gts, TensorType({DT_INT32}))
    .OUTPUT(assigned_gt_inds_pos, TensorType({DT_FLOAT, DT_FLOAT16}))
    .REQUIRED_ATTR(pos_iou_thr, Float)
    .REQUIRED_ATTR(min_pos_iou, Float)
    .REQUIRED_ATTR(gt_max_assign_all, Bool)
    .OP_END_FACTORY_REG(GridAssignPositive)
#endif // OPS_PROTO_DEF_GRIDASSIGNPOSITIVE

} // namespace ge

#endif // OPS_OP_PROTO_INC_GRIDASSIGNPOSITIVE_H_
