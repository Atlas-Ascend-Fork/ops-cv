# ResizeTrilinear

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

## Function Description

- Operator function: This operator resizes a 5-D Tensor to the specified new depth, new height and new width using trilinear interpolation.

- Calculation formula:

  Taking the D axis as an example (the H and W axes are symmetric), the source sampling coordinate mapped from output coordinate $i$ is:

  $$
  \mathrm{src}_{i} =
  \begin{cases}
  \mathrm{scale} \times i, & \text{align\_corners=true} \\
  \mathrm{scale} \times (i + 0.5) - 0.5, & \text{half\_pixel\_centers=true} \\
  \mathrm{scale} \times i, & \text{otherwise}
  \end{cases}
  $$

  where the scale factor $\mathrm{scale}$ is:

  $$
  \mathrm{scale} =
  \begin{cases}
  \dfrac{I - 1}{O - 1}, & \text{align\_corners=true and } O > 1 \\
  \dfrac{I}{O}, & \text{otherwise}
  \end{cases}
  $$

  Here, $I$ is the input size of the axis and $O$ is the output size of the axis. The sampling coordinate is rounded down to obtain two adjacent input indices $\mathrm{src}_{0}$ and $\mathrm{src}_{1}$ (the upper bound is clamped to $I-1$), and the interpolation weight between the two indices is $\lambda = \mathrm{src}_{i} - \mathrm{src}_{0}$; a sampling coordinate smaller than 0 is treated as 0. The D, H and W axes each take two adjacent indices, giving 8 input points in total, and the output is the trilinearly weighted sum:

  $$
  y = \sum_{d \in \{0,1\}} \sum_{h \in \{0,1\}} \sum_{w \in \{0,1\}} \lambda_{d}\lambda_{h}\lambda_{w} \times x[\mathrm{src}_{d}, \mathrm{src}_{h}, \mathrm{src}_{w}]
  $$

  where $\lambda_{0} = 1 - \lambda$ and $\lambda_{1} = \lambda$ are the linear interpolation weights of each axis.

## Parameter Description

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 170px">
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
      <td>x</td>
      <td>Input</td>
      <td>Input Tensor. It has five dimensions. The supported formats are NCDHW and NDHWC. It is the input x in the formula.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>NCDHW, NDHWC</td>
    </tr>
    <tr>
      <td>size</td>
      <td>Input</td>
      <td>A one-dimensional Tensor that contains three elements (new_depth, new_height, new_width). It specifies the D, H and W dimensions of the output Tensor, corresponding to the output size O in the formula.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>Attr</td>
      <td>A boolean value. The default value is false. If it is true, the centers of the 8 corner pixels of the input and output Tensors are aligned, preserving the values at the corner pixels, corresponding to the branch where scale takes `(I-1)/(O-1)` in the formula.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>half_pixel_centers</td>
      <td>Attr</td>
      <td>A boolean value. The default value is false. If it is true, the sampling coordinates are computed in the half-pixel-center manner, corresponding to the branch where src<sub>i</sub> takes `scale*(i+0.5)-0.5` in the formula.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output Tensor. It has five dimensions, with shape [batch, channels, new_depth, new_height, new_width] (NCDHW) or [batch, new_depth, new_height, new_width, channels] (NDHWC). It is the output y in the formula.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>NCDHW, NDHWC</td>
    </tr>
  </tbody></table>

## Constraints

- Every dimension of x and y must be greater than 0, otherwise the operator reports an error.
- The behavior on non-contiguous input Tensors is undefined. Converting the input to a contiguous Tensor before invocation is recommended.

## Invocation Description

| Invocation Method | Invocation Sample | Description |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| Graph mode invocation | [test_geir_resize_trilinear](./examples/test_geir_resize_trilinear.cpp) | Invoke the ResizeTrilinear operator by constructing a graph with the [operator IR](./op_graph/resize_trilinear_proto.h). |
