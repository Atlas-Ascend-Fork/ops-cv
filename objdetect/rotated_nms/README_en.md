# RotatedNMS

English | [简体中文](./README.md)

## Product Support

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    √     |

## Function Description

Operator function: the RotatedNMS operator performs non-maximum suppression on rotated boxes in descending order of scores. It iteratively removes lower scoring boxes whose intersection-over-union (IoU) with any kept box is greater than `iou_threshold`, and outputs the kept rotated boxes together with their indices. The operator runs on the AI CPU.

## Parameter Description

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output/Attr</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>boxes</td>
      <td>Input</td>
      <td>A 2D tensor of shape [N, 5]. Each row is a rotated box in (x, y, w, h, angle) format, where angle is the rotation angle.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scores</td>
      <td>Input</td>
      <td>A 1D tensor of shape [N], the score of each rotated box.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>labels</td>
      <td>Input</td>
      <td>A 1D tensor of shape [N], the label of each rotated box. It is not used by the current implementation.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>selected_detections</td>
      <td>Output</td>
      <td>A 2D tensor of shape [M, 5], the kept rotated boxes sorted in decreasing order of scores, where M is the number of kept boxes.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>keep_indices</td>
      <td>Output</td>
      <td>A 1D tensor of shape [M], the indices of the kept boxes in the input boxes.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>iou_threshold</td>
      <td>Attr</td>
      <td>Required attribute, the IoU threshold. Boxes with lower scores and an IoU greater than this threshold are suppressed.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_angle</td>
      <td>Attr</td>
      <td>Optional attribute, whether the angle in boxes is in degrees, default true. When false, the angle is parsed as radians.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- boxes must be a 2D tensor whose second dimension is 5, scores must be a 1D tensor, and the number of score elements must be equal to the first dimension of boxes.
- The current kernel implementation is written for FLOAT boxes and scores and INT32 keep_indices, and does not check data types; other data types do not cause an error, but the results are not guaranteed to be correct.
- Boxes with equal scores are kept in index order, because a stable sort is used.
- Buffers of the outputs selected_detections and keep_indices are allocated by the caller as [N, 5] and [N]; the operator only writes the kept boxes and updates the actual number.
- Dynamic shape is supported on the first dimension (N).

## Invocation Description

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph mode invocation | [test_geir_rotated_nms](./examples/test_geir_rotated_nms.cpp)   | Call the RotatedNMS operator by building a graph through [operator IR](../../common/inc/op_graph/op_cv_proto_extend.h). |
