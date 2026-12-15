# BlendFaceBgPartOne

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

Accumulates a face image into three background accumulation buffers at the position specified by `face_rect`. This is the first stage of the BlendFaceBg fusion pipeline. For every face pixel `(r, x)` (`0 <= r < h`, `0 <= x < w`) and channel `c` (`c = 0, 1, 2`), let `m = face_mask[r, x, 0]`, `dst_row = r + top`, and `dst_col = left + x`:

```text
acc_face[dst_row, dst_col, c] += face_img[r, x, c] * m
acc_mask[dst_row, dst_col, c] += m
max_mask[dst_row, dst_col, c] = max(max_mask[dst_row, dst_col, c], m)
```

The three outputs are in-place accumulators that share storage with the same-named inputs. Pixels outside the rectangle keep their previous bit patterns. A UINT8 `face_img` is widened exactly to float32 before multiply-add.

## Parameter Description

| Parameter | Input/Output/Attr | Description | Data Type | Format |
| :---- | :---- | :---- | :---- | :---- |
| face_img | Input | Face image, `(h, w, 3)` | FLOAT32, UINT8 | ND |
| face_rect | Input | Placement rectangle `(4,)` in `[left, top, right, bottom]` form; only `left` and `top` are used | INT32 | ND |
| face_mask | Input | Face mask, `(h, w, 1)`, broadcast over channels | FLOAT32 | ND |
| acc_face | Input/Output | Face accumulation buffer, `(h_out, w_out, 3)`, updated in place | FLOAT32 | ND |
| acc_mask | Input/Output | Mask accumulation buffer, `(h_out, w_out, 3)`, updated in place | FLOAT32 | ND |
| max_mask | Input/Output | Maximum-mask buffer, `(h_out, w_out, 3)`, updated in place | FLOAT32 | ND |

## Constraints

- All tensors must be contiguous ND. The last dimension of `face_img` must be 3, the last dimension of `face_mask` must be 1, and the first two dimensions of `face_mask` must match `face_img`.
- The three accumulator buffers must have the same shape `(h_out, w_out, 3)`; each output shares storage with the same-named input.
- `face_rect` must satisfy `0 <= left`, `0 <= top`, `left + w <= w_out`, and `top + h <= h_out`; out-of-bounds rectangles are undefined.
- Empty tensors (any zero dimension), non-3-D ranks, channel dimensions other than 3, and `face_rect` lengths other than 4 are rejected.
- Only Ascend 950PR/950DT (DAV_3510) is supported. A UINT8 `face_img` is widened exactly to FLOAT32 first.

## Invocation Description

| Method | Example | Description |
| :---- | :---- | :---- |
| ACLNN | [test_aclnn_blend_face_bg_part_one](examples/test_aclnn_blend_face_bg_part_one.cpp) | Call the two-stage `aclnnBlendFaceBgPartOne` API; the three output buffers are updated in place. |
| GE graph mode | [test_geir_blend_face_bg_part_one](examples/test_geir_blend_face_bg_part_one.cpp) | Build a graph using the [operator IR](op_graph/blend_face_bg_part_one_proto.h). |
