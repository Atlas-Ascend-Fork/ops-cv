# GIoU

## Product Support

| Product                                                      | Support  |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT series products</term>              |     √    |
| <term>Atlas A3 series products</term>                        |    √     |
| <term>Atlas A2 series products</term>                        |    √     |
| <term>Atlas 200I/500 A2 inference products</term>            |     √     |
| <term>Atlas inference series products</term>                 |     ×     |
| <term>Atlas training series products</term>                  |     √     |

## Function Description

- Operator function: computes the Generalized Intersection over Union (GIoU)
  metric. Given pairwise-paired predicted boxes `bboxes` and ground-truth boxes
  `gtboxes`, outputs the generalized overlap metric (not a loss) in [-1, 1].
  Paired with the reverse operator GIoUGrad in training chains
  (1 - GIoU is the GIoU loss).

- Formula:

  $$
  overlap = \frac{I}{D + \epsilon} - \frac{Ac - D}{Ac + \epsilon}, \quad \epsilon = 10^{-9}
  $$

  where I is the intersection area and Ac the minimal enclosing box area; the
  denominator D is the union $U = A_b + A_g - I$ when mode="iou", or the gt
  foreground area $A_g$ when mode="iof". The denominator epsilon matches the
  reverse operator g_io_u_grad (aligned with torchvision
  generalized_box_iou_loss(eps=1e-9)).

- Implementation: the kernel is written in PyPTO (pypto_pro DSL,
  op_kernel/g_io_u.py) and delivered through the offline opc build via
  enable_pypto_kernel; fp16 inputs are widened to fp32 at kernel entry and
  narrowed back with round-to-nearest-even at exit.

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output/Attr</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>bboxes</td>
      <td>Input</td>
      <td>Predicted boxes, 2D Tensor, shape=(4, N), row-major. Rows are [x,y,w,h] (center+size) when trans=true, or [x1,y1,x2,y2] (corners) when trans=false.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gtboxes</td>
      <td>Input</td>
      <td>Ground-truth boxes, 2D Tensor, shape=(4, M), rows as bboxes. Only M=N is supported (is_cross=false, paired).</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>overlap</td>
      <td>Output</td>
      <td>GIoU metric values, 2D Tensor, shape=(1, N), in [-1, 1]. Compose 1 - GIoU on the caller side for the loss.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>trans</td>
      <td>Attr</td>
      <td>Bool. true for xywh (center+size) format, false for xyxy (corner) format. Default: false.</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_cross</td>
      <td>Attr</td>
      <td>Bool. false means M=N (one-to-one), true means cross computation. Default: true. Only is_cross=false is supported, so set it to false explicitly.</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mode</td>
      <td>Attr</td>
      <td>String. "iou" uses the union area as denominator, "iof" uses the gt foreground area. Default: "iou".</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- Only is_cross=false is supported (M=N, pairwise). is_cross defaults to true, so it must be set to false explicitly; otherwise the operator fails.
- mode supports both "iou" and "iof".
- Only float16/float32 are supported, and both inputs must share the same dtype (mixed or unsupported dtypes are rejected by infershape and re-checked in tiling).
- Inputs must be 2D with the first dim equal to 4 (invalid rank/first-dim values are rejected at graph build time).
- Empty tensors are supported (N=0 outputs (1, 0)); N != M still raises an error.
- Special-value inputs are undefined/unsupported: the output for coordinates containing NaN/Inf or other non-finite values is neither defined nor guaranteed; callers should filter special values themselves.
- Contiguous tensors are required (non-contiguous tensors are auto-contiguous).
- float16 inputs are internally computed in float32 for accuracy.

## Invocation

| Invocation | Sample | Description |
| ------------ | ------------ | ------------ |
| Graph mode | [test_geir_g_io_u.cpp](./examples/test_geir_g_io_u.cpp) | Calls GIoU through the [operator IR](./op_graph/g_io_u_proto.h) |
