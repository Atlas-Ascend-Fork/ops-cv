# RoiExtractor

## Product Support

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                           |     √    |
| <term>Ascend 950PR&950DT products</term>                     |     √    |
| <term>Atlas A3 products</term>                               |     ×    |
| <term>Atlas A2 products</term>                               |     ×    |
| <term>Atlas 200I/500 A2 inference products</term>            |     ×    |
| <term>Atlas inference products</term>                        |     ×    |
| <term>Atlas training products</term>                         |     ×    |

## Overview

The `RoiExtractor` operator extracts multi-level FPN (Feature Pyramid Network) RoI features. It assigns each RoI to a feature pyramid level based on its scale, then performs bilinear RoIAlign pooling on the corresponding feature map.

## Parameter Description

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
| :----- | :------------- | :--- | :------- | :------- |
| features | Input | Multi-level feature map TensorList (DYNAMIC_INPUT, 1 to 4 levels), logical NCHW `[N, C, H_l, W_l]` (ND format); dtype and C are consistent across levels, and H/W differ by level. | FLOAT16, FLOAT | ND |
| rois | Input | RoI boxes, ND `(N, 5) = [batch_idx, x0, y0, x1, y1]` (out-of-range batch_idx is clamped) or `(N, 4)` (batch_idx is always 0, legacy compatible), with coordinates in the original image coordinate system as floating-point values. | FLOAT16, FLOAT | ND |
| index | Optional input | OPTIONAL_INPUT reserved for fusion (int32); ignored by the kernel and not used in computation. | INT32 | ND |
| y | Output | Pooled features, NCHW `[N, C, pooled_height, pooled_width]` (ND format), with the same dtype as features. | FLOAT16, FLOAT | ND |
| finest_scale | Attribute | Base scale of the finest level (level intervals are divided by $2^k \cdot finest\_scale$), default value 56. | INT | - |
| roi_scale_factor | Attribute | IR-reserved attribute, not used in computation, default value 0. | FLOAT | - |
| spatial_scale | Attribute | Coordinate mapping scale of each level; the length must equal the number of levels L; default value {1/4, 1/8, 1/16, 1/32}. | LIST_FLOAT | - |
| pooled_height | Attribute | Output pooled height, default value 7. | INT | - |
| pooled_width | Attribute | Output pooled width, default value 7. | INT | - |
| sample_num | Attribute | Number of samples per bin; 0 means adaptive $\lceil bin \rceil$. The actual grid is subject to the triple truncation constraints, and when exceeded is no longer $sn \times sn$; default value 0. | INT | - |
| pool_mode | Attribute | Pooling mode; only "avg" is supported; default value "avg". | STRING | - |
| aligned | Attribute | Half-pixel alignment ($-0.5$ offset), consistent with the legacy REG_OP by default; default value true. | BOOL | - |

## Constraints

- dtype: fp16/fp32 (features and rois identical; fp16 computed in fp32 domain)
- Levels: 1-4; rois last dim: 4 or 5; pool_mode: "avg" only
- Sampling grid: per-axis <= 65535, per-bin gw*gh <= 65535, total samples <= 1e11 (per-bin cap tightens with output size)
- Element totals: output <= 2e8, per-level <= 5e8; dims within int32 range
- features N=0 only allowed with rois N=0

## Invocation

| Path | Entry | Notes |
|---|---|---|
| GE graph mode | [Operator IR](op_graph/roi_extractor_proto.h) | Build the graph via `REG_OP(RoiExtractor)` registration |
| ONNX import | [ONNX plugin](../../common/src/framework/roi_extractor_onnx_plugin.cpp) | RoiExtractor nodes in ONNX graphs are parsed into GE graphs by the in-repo plugin |
| aclnn API | Not provided | The operator is registered as `aclnn_exclude`; no aclnn entry point |

## Validation

- L0: 6 functional test cases (CSV, all passing in GEIR + kernel TTK modes)
- L1: 23 generalization test cases (CSV, all passing)
- L2: 4 negative test cases (CSV, disabled by design `is_enabled=False`; rejection paths covered by UT)
- UT: Host tiling + infershape unit tests

## Notes

- Semantics aligned with mmdetection `SingleRoIExtractor`
- rois supports both (K,5) and (K,4) formats (batch_idx=0 for 4-column)
