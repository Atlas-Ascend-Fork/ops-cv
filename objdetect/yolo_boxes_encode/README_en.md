# YoloBoxesEncode

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :---- | :----: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

Encodes anchor boxes `anchor_boxes` and ground-truth boxes `gt_bboxes` into YOLO regression deltas `encoded_bboxes`. For each box it computes FLOAT32 centers `(x0+x1)/2`, `(y0+y1)/2` and widths/heights `x1-x0`, `y1-y0`.

The center outputs are `clip((gt_center-anchor_center)/stride + 0.5, 1e-6, 1-1e-6)`, and the size outputs are `ln(clamp(gt_size/anchor_size, 1e-6, 65504))`. `stride` is converted as INT32→FLOAT32→FLOAT16→FLOAT32 in both modes; `high_performance` additionally rounds FLOAT32 box inputs and outputs through FLOAT16.

## Parameter Description

| Parameter | Input/Output/Attr | Description | Data Type | Format |
| :---- | :---- | :---- | :---- | :---- |
| anchor_boxes | Input | Anchor boxes, `[N,4]`, contiguous ND | FLOAT16, FLOAT32 | ND |
| gt_bboxes | Input | Ground-truth boxes, `[N,4]`, same dtype as anchor_boxes | FLOAT16, FLOAT32 | ND |
| stride | Input | Stride for each box, `[N]` | INT32 | ND |
| encoded_bboxes | Output | Encoded result, `[N,4]`, same dtype as the box inputs | FLOAT16, FLOAT32 | ND |
| performance_mode | Optional attr | `high_precision` or `high_performance`; defaults to `high_precision` | STRING | - |

## Constraints

- `1 <= N <= 20480`; `anchor_boxes`/`gt_bboxes` must have shape `[N,4]` and match each other; `stride` must have shape `[N]`.
- All three inputs must be contiguous ND; `anchor_boxes` and `gt_bboxes` must share a dtype of FLOAT16 or FLOAT32; `stride` must be INT32.
- Only `performance_mode` values `high_precision`/`high_performance` are supported; the output dtype matches the box inputs.
- Empty tensors, out-of-range N, dtype mismatches, and non-INT32 stride are rejected by inference/validation.
- Arithmetic and non-finite classification follow the ordered FLOAT32 semantics of the existing YoloBoxesEncode implementation; the FLOAT16 roundtrip in `high_performance` is required.

## Invocation Description

| Method | Example | Description |
| :---- | :---- | :---- |
| GE graph mode | [test_geir_yolo_boxes_encode](examples/test_geir_yolo_boxes_encode.cpp) | Build a graph using the existing YoloBoxesEncode [operator IR](../../common/inc/op_graph/op_cv_proto_extend.h). |
