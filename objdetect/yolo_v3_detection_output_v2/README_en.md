# YoloV3DetectionOutputV2

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :--- | :---: |
| <term>Ascend 960PR&960DT products</term> | × |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

- This operator is implemented with CANNBot DSL (Domain-Specific Language).

## Function Description

- Operator function: YOLO V3 detection post-processing. The only public dynamic input is the tensor list `x` (`N = 3S + 1`); `windex`/`hindex` are not exposed to users but are generated internally in row-major grid order (equivalent to the fusion pass generating `windex_i[p] = p % W_i` and `hindex_i[p] = p // W_i` from feature-map `H_i`/`W_i`). The operator performs coordinate decoding, object-confidence filtering, class-score filtering, per-class stable TopK and greedy NMS, and packs boxes in compact attribute planes together with the valid box count per batch.

- Formulas:

  The order of `x` is fixed as:

  ```text
  x = [coord_0..coord_{S-1}, obj_0..obj_{S-1}, class_0..class_{S-1}, img_info]
  ```

  Execution is independent per batch sample. Let `S` be the number of detection heads (scales), `N = 3S + 1`, and let feature-map width/height of scale `i` be `W_i`/`H_i`, with grid length `hw_i = H_i * W_i`. For anchor `a` and flattened grid position `p ∈ [0, hw_i)` (`c = p % W_i`, `r = p // W_i`):

  $$
  c_x = \frac{(p_x + c) / W_i \cdot netW - padX}{newW}, \quad
  c_y = \frac{(p_y + r) / H_i \cdot netH - padY}{newH}
  $$

  $$
  b_w = \frac{\exp(t_w) \cdot a_w}{newW}, \quad
  b_h = \frac{\exp(t_h) \cdot a_h}{newH}
  $$

  The plane order of `coord_i` is `x, y, h, w`, and `a_w`/`a_h` come from `biases`. When `resize_origin_img_to_net=false` (letterbox), `scale = min(netW/imgW, netH/imgH)`, `newW = imgW * scale`, `newH = imgH * scale`, `padX = (netW - newW) / 2`, and `padY = (netH - newH) / 2`; when `true`, `newW = netW`, `newH = netH`, and `padX = padY = 0`.

  Pixel coordinates and clipping:

  $$
  x_1 = \max(0, (c_x - b_w / 2) \cdot imgW), \quad
  y_1 = \max(0, (c_y - b_h / 2) \cdot imgH)
  $$

  $$
  x_2 = \min(imgW - 1, (c_x + b_w / 2) \cdot imgW), \quad
  y_2 = \min(imgH - 1, (c_y + b_h / 2) \cdot imgH)
  $$

  Filtering and NMS:

  - If `obj <= obj_threshold`, the candidate object confidence is set to 0;
  - `score = obj * class_i[b, k, a * hw_i + p]`; only candidates with `score > score_threshold` (strictly greater) enter NMS for that class;
  - Candidates of each class are stably sorted by `score` in descending order, truncated to `pre_nms_topn`, and greedily suppressed when `IoU > iou_threshold` (`intersection > (areaA + areaB) * iou_threshold / (1 + iou_threshold)`);
  - The accumulated output count per batch is bounded by `post_nms_topn`, and processing stops early once the limit is reached;
  - Each batch packs valid boxes compactly per attribute plane in `[x1, y1, x2, y2, score, label]` order: `n = box_out_num[b, 0]`, each plane has length `n` with no gaps, and `box_out_num[b, 0]` records the valid box count.

## Parameters

<table style="table-layout: fixed; width: 1576px">
<colgroup>
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 600px">
<col style="width: 300px">
<col style="width: 170px">
</colgroup>
<thead>
<tr>
<th>Parameter</th>
<th>Input/Output/Attribute</th>
<th>Description</th>
<th>Data Type</th>
<th>Format</th>
</tr>
</thead>
<tbody>
<tr>
<td>x</td>
<td>Input</td>
<td>Dynamic input list of length N = 3S + 1: S coord_i tensors ([batch, boxes*4, L_i]), S obj_i tensors ([batch, L'_i]), S class_i tensors ([batch, classes, L'_i]) and one img_info tensor ([batch, 4], [batch*4] or [batch, 4, 1, 1], order [netH, netW, imgH, imgW]). All elements share one dtype (float16 or float32).</td>
<td>FLOAT16, FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>biases</td>
<td>Attribute</td>
<td>Anchor width/height list; its length must be S * 2 * boxes, ordered by scale and then anchor as (w, h). Required.</td>
<td>FLOAT list</td>
<td>-</td>
</tr>
<tr>
<td>boxes</td>
<td>Attribute</td>
<td>Number of anchors per grid point. Default value: 3.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>coords</td>
<td>Attribute</td>
<td>Number of coordinate parameters; must be 4, corresponding to (x, y, w, h). The input coordinate plane order is x, y, h, w. Default value: 4.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>classes</td>
<td>Attribute</td>
<td>Number of classes in [1, 80]. Default value: 80.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>relative</td>
<td>Attribute</td>
<td>Whether coordinates are handled in relative mode; the prototype requires True. Default value: True.</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>obj_threshold</td>
<td>Attribute</td>
<td>Object-confidence threshold; candidates with obj <= obj_threshold have confidence set to 0. Default value: 0.5.</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>score_threshold</td>
<td>Attribute</td>
<td>Class-score threshold; the final score obj * class must be strictly greater than it to enter NMS. Default value: 0.5.</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>iou_threshold</td>
<td>Attribute</td>
<td>NMS IoU threshold; a lower-score same-class box is suppressed when its IoU with a kept box exceeds it. Default value: 0.45.</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>pre_nms_topn</td>
<td>Attribute</td>
<td>Maximum number of candidates kept per class before NMS; must be greater than 0. Default value: 512.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>post_nms_topn</td>
<td>Attribute</td>
<td>Maximum number of output boxes per batch and the output capacity, in [1, 1024]. Default value: 512.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>N</td>
<td>Attribute</td>
<td>Total number of input tensors in x; must satisfy N = 3S + 1. Default value: 10.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>resize_origin_img_to_net</td>
<td>Attribute</td>
<td>Image resize mode: false for aspect-preserving letterbox resize; true for direct resize to the network input size. Default value: False.</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>out_box_dim</td>
<td>Attribute</td>
<td>Dimension of box_out: 3 for [batch, 6, post_nms_topn]; 2 for [batch, 6 * post_nms_topn]; the packing is identical. Default value: 3.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>box_out</td>
<td>Output</td>
<td>Detection boxes with 6 attribute planes x1, y1, x2, y2, score and label; only the first n = box_out_num[b, 0] entries are valid, stored compactly per attribute plane (plane length n, total valid length 6*n).</td>
<td>Same as x</td>
<td>ND</td>
</tr>
<tr>
<td>box_out_num</td>
<td>Output</td>
<td>Valid detection box count per batch, shape [batch, 8]; only box_out_num[b, 0] is valid.</td>
<td>INT32</td>
<td>ND</td>
</tr>
</tbody>
</table>

## Constraints

- Only `x` is exposed; `windex`/`hindex` are not inputs. Elements of `x` must be torch.Tensor; all inputs must be on the same device with the same dtype, and only FLOAT16 and FLOAT are supported.
- `N` must satisfy `N = 3S + 1` and be at least 4; `len(x) == N`; the length of `biases` must equal `S * 2 * boxes`; the second dimension of `coord_i` must equal `boxes * 4`; all scale inputs share the same batch dimension.
- `coords` must be 4; `classes` is in [1, 80]; `relative` must be True; `pre_nms_topn` must be greater than 0; `post_nms_topn` is in [1, 1024]; `out_box_dim` is 2 or 3.
- The last dimension of `coord_i`/`obj_i`/`class_i` may contain alignment padding; only the first `H_i * W_i` or `boxes * H_i * W_i` logical elements participate. The order of `img_info` is `[netH, netW, imgH, imgW]`.
- Feature-map dimensions `H_i`/`W_i` are determined as follows: if `coord_i` or `obj_i` preserves the `H_i`/`W_i` dimensions (for example, 4-D tensors), they are used directly; if the flattened doc shape is used with `H_i == W_i`, the dimensions are derived from `H_i * W_i`; for flattened non-square grids, pass `feat_hw=[(H_i, W_i), ...]` explicitly.
- `box_out` is written compactly with plane length `n`; do not use `post_nms_topn` as the plane stride. `out_box_dim=2` only flattens `[batch, 6, post_nms_topn]` to `[batch, 6 * post_nms_topn]`.
- Each scale requires `H_i * W_i * sizeof(dtype) >= 32 Byte`; `H_i` and `W_i` must be statically known for index generation.

## Calling Guide

This operator is a CANNBot DSL AOT (Ahead-of-Time) Native exported operator. It does not provide an aclnn interface or GE graph-mode invocation and is called from Python through the DSL publish entry:

```python
import torch
import torch_npu  # noqa: F401
from yolo_v3_detection_output_v2 import yolo_v3_detection_output_v2

B, boxes, classes = 1, 3, 1
H, W = 4, 4
hw = H * W
coord = torch.randn(B, boxes * 4, hw, dtype=torch.float16, device="npu:0")
obj = torch.randn(B, boxes * hw, dtype=torch.float16, device="npu:0")
cls = torch.randn(B, classes, boxes * hw, dtype=torch.float16, device="npu:0")
img_info = torch.tensor([[416.0, 416.0, 416.0, 416.0]], dtype=torch.float16, device="npu:0")
biases = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
box_out, box_out_num = yolo_v3_detection_output_v2(
    [coord, obj, cls, img_info], biases,
    boxes=boxes, classes=classes, N=4,
)
```

The Python entry resolves published AOT artifacts according to `CANNBOTDSL_NATIVE_BINARY_MODE` (default `prefer`): after installing the custom package it preferentially loads the packaged Native Host archive and device kernels, and falls back to runtime JIT (Just-in-Time) compilation if not found; when set to `require`, only AOT artifacts are allowed and a missing artifact raises an error. Without installation, point `ASCEND_CUSTOM_OPP_PATH` at `packages/vendors/<vendor_name>_cv` in the unpacked run package.

## Implementation Notes

- Implemented with CANNBot DSL (`cannbotdsl`/`opkit`). The only source is `op_dsl/yolo_v3_detection_output_v2.py`; there is no C++ code under `op_host`/`op_kernel`/`op_api`.
- `@export("yolo_v3_detection_output_v2")` publishes AOT artifacts as Native exports: 2 data types × S∈{1, 3} × classes∈{1, 80} × 2 resize modes give 16 configurations. Device kernels (`.o` and `.json`) are placed under `kernel/ascend950/yolo_v3_detection_output_v2/`, indexed by `binary_info_config.json`, and published with a Native Host archive.
- Package command: `bash build.sh --pkg --soc=ascend950 --ops=yolo_v3_detection_output_v2`.

## Reference

- [Simplified Chinese README](README.md)
- [Operator source](op_dsl/yolo_v3_detection_output_v2.py)
