# ResizeLinearGrad

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :---- | :----: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function Description

- Operator function: computes the backward pass of [ResizeLinear](../resize_linear/README_en.md).
- Calculation formula:

  Let $\lambda(x_i)$ denote the interpolation weight of input position $x_i$ for forward output position $x$. The backward pass accumulates the output gradient into the input gradient as follows:

  $$
  \mathrm{gradInput}(x_i) \mathrel{+}= \mathrm{gradOut}(x) \cdot \lambda(x_i)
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
      <td>grads</td>
      <td>Input</td>
      <td>3D tensor with logical shape [N,C,L_out], containing the gradient of the forward ResizeLinear output and corresponding to gradOut in the formula.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>original_image</td>
      <td>Input</td>
      <td>3D tensor with logical shape [N,C,L_in], providing the shape of the forward ResizeLinear input; its N and C dimensions match those of grads.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>3D tensor with logical shape [N,C,L_in], containing the gradient of the forward ResizeLinear input and having the same shape as original_image.</td>
      <td>FLOAT16, FLOAT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>Optional attr</td>
      <td><ul><li>bool type, same meaning as the align_corners of forward ResizeLinear, which determines the coordinate mapping mode of interpolation: when set to true, the corner pixel centers of the input and output tensors are aligned and the gradient is scattered back at the coordinate ratio of $(L_{in}-1)/(L_{out}-1)$; when set to false, the half pixel mode is used.</li><li>When the L dimension of grads is the same as that of y, the backward pass performs a pure copy and this attribute is not involved in the calculation.</li><li>The default value is false.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>Optional attr</td>
      <td><ul><li>The scale attribute of forward ResizeLinear (the multiplier of the output L dimension). In the backward pass, the output gradient is scattered back to the input positions by weight accordingly: when align_corners=false and scale is greater than 0, the effective scaling factor scaleL takes 1/scale for coordinate mapping; when scale is less than or equal to 0 (including the default), scaleL is calculated as $L_{in}/L_{out}$.</li><li>When the L dimension of grads is the same as that of y, the backward pass performs a pure copy and this attribute is not involved in the calculation.</li><li>The default value is 0.0.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>input_size</td>
      <td>Attr</td>
      <td>Optional, ListInt, default {-1}. Carries the shape information of the output y: when it is the default value {-1} or is not a 3-element list, the input_size input is invalid, the original_image input is required, and the output shape is derived from original_image with validity check on it. When it is a 3-element list (N, C, L), it carries the shape of the output y, and N must be greater than or equal to 0 while C and L must be greater than 0, otherwise the operator fails validation; in this case no validity check is performed on original_image (a tensor with shape 0 can be passed in), and the output shape is derived from input_size.</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## Constraints

- When input_size is the default value {-1} or is not a 3-element list, the input_size input is invalid, the original_image input is required, and the output shape is derived from original_image and original_image is validated. When input_size is a 3-element list (N, C, L), it carries the shape of the output y, and N must be greater than or equal to 0 while C and L must be greater than 0, otherwise the operator fails validation; in this case no validity check is performed on original_image (a tensor with shape 0 can be passed in), and the output shape is derived from input_size.
- grads must be a 3D tensor (in NCL layout, with shape (N, C, L_out)), original_image must be a 3D tensor (with shape (N, C, L_in)), y has the same shape as original_image, and each dimension size must be greater than 0.
- When the L dimension of grads is the same as that of y, the backward pass performs a pure copy (grads is passed back as-is), and the align_corners and scale attributes are not involved in the calculation.
- The scale attribute must be a finite value. When any of the preceding constraints is violated, the operator fails validation and is rejected. For detailed constraints, see the [interface document](../upsample_bilinear2d_grad/docs/aclnnUpsampleLinear1dBackward_en.md).

## Invocation Description

| Invocation Method | Sample Code | Description |
| ---- | ---- |----|
| aclnn API  | [test_aclnn_resize_linear_grad](examples/test_aclnn_resize_linear_grad.cpp) | Call the ResizeLinearGrad operator through the [aclnnUpsampleLinear1dBackward](../upsample_bilinear2d_grad/docs/aclnnUpsampleLinear1dBackward_en.md) API. |
| GE graph mode | -  | Call the ResizeLinearGrad operator by building a graph through [operator IR](op_graph/resize_linear_grad_proto.h). |
