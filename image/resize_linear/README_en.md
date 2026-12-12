# ResizeLinear

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :---- | :----: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |

## Function Description

- Operator function: resizes an image to the specified size using single linear interpolation.
- Calculation formula:

  For 1D data, the two surrounding points are used for weighted interpolation
  $$
  y = \frac{x_1 - x}{x_1 - x_0}y_0 + \frac{x - x_0}{x_1 - x_0}y_1
  $$

## Parameter Description

<table style="undefined;table-layout: fixed; width: 1005px">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 300px">
    <col style="width: 250px">
    <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output/Attr</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>3D tensor of the input image, with the shape (N, C, L), corresponding to x in the formula.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>size</td>
      <td>Input</td>
      <td>1D INT32 tensor of length 1, giving the size of the output L dimension.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Image resized by single linear interpolation, corresponding to y in the formula.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>Optional attr</td>
      <td><ul><li>A boolean that determines the mapping of interpolation coordinates: when set to true, the input and output tensors are aligned by the center of the corner pixels, and the interpolation coordinates are mapped as $L \times \frac{L_{src}-1}{L_{dst}-1}$; when set to false, the half-pixel mode is used, and the interpolation coordinates are mapped as $(L+0.5) \times scaleL - 0.5$.</li><li>When the output L equals the input L, the output is a pure copy of the input, and this attribute does not participate in the calculation.</li><li>The default value is false.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>Optional attr</td>
      <td><ul><li>The size multiplier for the output L dimension. The value must be finite. When align_corners=false and scale is greater than 0, the effective scaling factor scaleL is 1/scale and participates in the coordinate mapping; when scale is less than or equal to 0 (including the default), scaleL is calculated as $L_{src}/L_{dst}$.</li><li>When the output L equals the input L, the output is a pure copy of the input, and this attribute does not participate in the calculation.</li><li>The default value is 0.0.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## Constraints

- x must be a 3D tensor (in NCL layout, with the shape (N, C, L)); the N and C dimensions of x and y must be the same, and every dimension must be greater than 0.
- size must be a 1D tensor of the INT32 type, with exactly 1 element; its value must be greater than 0 and equal to the L dimension of the output y.
- The attribute scale must be a finite value. When it is +inf, -inf, or NaN, the operator fails validation and is rejected; the remaining value domain of scale (for example, the sentinel semantics of non-positive values) is not further defined.
- When the output L equals the input L, the operator performs a pure copy, and the align_corners and scale attributes do not participate in the calculation.
- The semantics of dynamic shape markers (-1 and -2) on x, size, and y are currently undefined, and no public material declares their support boundary.
- When any of the preceding constraints is violated, the operator reports an error and is rejected: the GE graph mode (operator IR) path fails in the shape inference or tiling validation stage and returns an error; for the parameter validation constraints and error code conventions (such as ACLNN_ERR_PARAM_INVALID, 161002) of the aclnn API (aclnnUpsampleLinear1d) path, see the [interface document](../upsample_linear1d/docs/aclnnUpsampleLinear1d_en.md).

## Invocation Description

| Invocation Method | Sample Code | Description |
| ---- | ---- |----|
| aclnn API  | [test_aclnn_resize_linear](examples/test_aclnn_resize_linear.cpp) | Call the ResizeLinear operator through the [aclnnUpsampleLinear1d](../upsample_linear1d/docs/aclnnUpsampleLinear1d_en.md) API. |
| GE graph mode | -  | Call the ResizeLinear operator by building a graph through [operator IR](op_graph/resize_linear_proto.h). |
