# RotatedIou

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

Computes the intersection-over-union (IoU) or intersection-over-foreground (IoF) between two sets of 2-D rotated boxes. The inputs are `boxes=[B,5,N]` and `query_boxes=[B,5,K]`; the five channels are `(cx,cy,w,h,theta_deg)` when `trans=false`, or `(x1,y1,x2,y2,theta_deg)` when `trans=true`. With `is_cross=true`, the output is `iou=[B,N,K]`; otherwise `N==K` is required and the output is `[B,N,1]`.

The kernel decodes both boxes, rotates the query into the reference frame, builds the intersection polygon and accumulates the edge contributions, then computes the IoU or IoF ratio. All intermediate arithmetic uses FLOAT32.

## Parameter Description

| Parameter | Input/Output/Attr | Description | Data Type | Format |
| :---- | :---- | :---- | :---- | :---- |
| boxes | Input | Reference rotated boxes, `[B,5,N]` | FLOAT32 | ND |
| query_boxes | Input | Query rotated boxes, `[B,5,K]` | FLOAT32 | ND |
| iou | Output | `[B,N,K]` when `is_cross=true`, otherwise `[B,N,1]` | FLOAT32 | ND |
| trans | Optional attr | `false` for `(cx,cy,w,h,theta)`, `true` for `(x1,y1,x2,y2,theta)`; defaults to `false` | BOOL | - |
| mode | Optional attr | `iou` or `iof`; defaults to `iou` | STRING | - |
| is_cross | Optional attr | Whether to compute the Cartesian product; `false` requires `N==K`; defaults to `true` | BOOL | - |
| v_threshold | Optional attr | Area threshold; only `0` is supported | FLOAT | - |
| e_threshold | Optional attr | Edge threshold; only `0` is supported | FLOAT | - |

## Constraints

- Inputs must be FLOAT32 with rank 3 and a second dimension of 5; the batch dimensions of boxes and query_boxes must match.
- `B` is in the range 1-8, `N` is at most 65472, `K` is at most 2000, and `B*N*K` is at most 31426560.
- With `is_cross=false`, `N==K` is required and the second output dimension is 1.
- `v_threshold` and `e_threshold` must be `0`. Empty tensors, non-3-D ranks, and channel dimensions other than 5 are rejected.
- Fast numerical domain: all finite inputs have absolute values at most `2^20` and angles at most `16384` degrees; box sizes are either 0 (padding, output 0) or within `[2^-20, 2^20]`. Same-direction collinear touching edges are undefined inputs.

## Invocation Description

| Method | Example | Description |
| :---- | :---- | :---- |
| GE graph mode | [test_geir_rotated_iou](examples/test_geir_rotated_iou.cpp) | Build a graph using the existing RotatedIou [operator IR](../../common/inc/op_graph/op_cv_proto_extend.h). |
