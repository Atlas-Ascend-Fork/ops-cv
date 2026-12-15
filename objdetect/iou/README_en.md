# Iou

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

Computes the intersection-over-union (IoU) or intersection-over-foreground (IoF) between two sets of rectangles. With `aligned=false`, it computes the Cartesian product of `bboxes[N,4]` and `gtboxes[M,4]` and returns `overlap[M,N]`. With `aligned=true`, it compares `bboxes[4,N]` and `gtboxes[4,N]` position by position and returns `overlap[N,1]`.

Let `Ab=(bx1-bx0+eps)*(by1-by0+eps)` and define `Ag` similarly. Let `delta=eps` for aligned pairs, or `eps==1 ? 1 : 0` for cross pairs. The intersection is `I = max(min(bx1,gx1)-max(bx0,gx0)+delta,0) * max(min(by1,gy1)-max(by0,gy0)+delta,0)`. IoU returns `I/(Ab-I+Ag)` and IoF returns `I/Ag`. Intermediate arithmetic uses FLOAT32; the result is rounded to the input dtype.

## Parameter Description

| Parameter | Input/Output/Attr | Description | Data Type | Format |
| :---- | :---- | :---- | :---- | :---- |
| bboxes | Input | Predicted boxes; `[N,4]` when `aligned=false`, `[4,N]` when `aligned=true` | FLOAT16, FLOAT32 | ND |
| gtboxes | Input | Ground-truth boxes; shape corresponds to bboxes | FLOAT16, FLOAT32 | ND |
| overlap | Output | `[M,N]` when `aligned=false`, `[N,1]` when `aligned=true` | FLOAT16, FLOAT32 | ND |
| mode | Optional attr | `iou` or `iof`; defaults to `iou` | STRING | - |
| eps | Optional attr | Area/intersection offset; supports `0`, `0.01`, `1`; defaults to `1.0` | FLOAT | - |
| aligned | Optional attr | Whether to compare aligned pairs; defaults to `false` | BOOL | - |

## Constraints

- bboxes and gtboxes must have the same dtype, either FLOAT16 or FLOAT32; the output dtype matches the inputs.
- With `aligned=false`, the last dimension of bboxes/gtboxes must be 4 and N, M must be positive. With `aligned=true`, the first dimension must be 4 and both inputs must have the same second dimension.
- Only `mode` values `iou`/`iof` and `eps` values `0`/`0.01`/`1` are supported.
- Empty tensors, non-2-D ranks, and dtype mismatches are rejected by inference/validation.
- Intermediate arithmetic uses FLOAT32; the output is rounded to the input precision.

## Invocation Description

| Method | Example | Description |
| :---- | :---- | :---- |
| GE graph mode | [test_geir_iou](examples/test_geir_iou.cpp) | Build a graph using the [operator IR](op_graph/iou_proto.h). |
