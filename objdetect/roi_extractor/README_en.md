# RoiExtractor

## Overview

The `RoiExtractor` operator extracts multi-level FPN (Feature Pyramid Network) RoI features. It assigns each RoI to a feature pyramid level based on its scale, then performs bilinear RoIAlign pooling on the corresponding feature map.

## Interface

| Input/Output | Type | Shape | Description |
|---|---|---|---|
| features (dynamic, 1-4) | float16/float32, ND, 4D | `[N, C, H_l, W_l]` | Multi-level feature maps (N/C consistent across levels) |
| rois | float16/float32, ND, 2D | `[K, 5]` or `[K, 4]` | RoIs: `[batch_idx, x0, y0, x1, y1]` (or `[x0, y0, x1, y1]` with batch=0) |
| index (optional) | int32 | `[K]` | Fusion-reserved, ignored (legacy non-310P behavior) |
| y | float16/float32, ND, 4D | `[K, C, pH, pW]` | Pooled RoI features |

### Attributes

| Name | Type | Default | Description |
|---|---|---|---|
| finest_scale | Int | 56 | Base scale for FPN level assignment |
| roi_scale_factor | Float | 0 | IR-reserved, not used |
| spatial_scale | ListFloat | {1/4, 1/8, 1/16, 1/32} | Spatial scale per level |
| pooled_height | Int | 7 | Output height |
| pooled_width | Int | 7 | Output width |
| sample_num | Int | 0 | Sampling grid (0 = adaptive ceil); actual grid subject to triple truncation limits |
| pool_mode | String | "avg" | Only "avg" supported |
| aligned | Bool | true | Half-pixel alignment (-0.5 offset) |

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
