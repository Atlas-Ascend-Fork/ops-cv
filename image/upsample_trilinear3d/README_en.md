# UpsampleTrilinear3d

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

- Operator function: This operator upsamples a 5-D input Tensor using trilinear interpolation, with the output size specified by output_size or scales.

- Calculation formula:

  Taking the D axis as an example (the H and W axes are symmetric), the source sampling coordinate mapped from output coordinate $i$ is:

  $$
  \mathrm{src}_{i} =
  \begin{cases}
  \mathrm{scale} \times i, & \text{align\_corners=true} \\
  \mathrm{scale} \times (i + 0.5) - 0.5, & \text{otherwise (default)}
  \end{cases}
  $$

  where the scale factor $\mathrm{scale}$ is:

  $$
  \mathrm{scale} =
  \begin{cases}
  \dfrac{I - 1}{O - 1}, & \text{align\_corners=true and } O > 1 \\
  \dfrac{I}{O}, & \text{output\_size mode} \\
  \dfrac{1}{s}, & \text{scales mode (}s\text{ is the scale of the axis)}
  \end{cases}
  $$

  Here, $I$ is the input size of the axis and $O$ is the output size of the axis. The sampling coordinate is rounded down to obtain two adjacent input indices $\mathrm{src}_{0}$ and $\mathrm{src}_{1}$ (the upper bound is clamped to $I-1$), and the interpolation weight between the two indices is $\lambda = \mathrm{src}_{i} - \mathrm{src}_{0}$; a sampling coordinate smaller than 0 is treated as 0; when $O = I$, $\mathrm{src}_{0} = \mathrm{src}_{1} = i$ and $\lambda = 0$ directly. The D, H and W axes each take two adjacent indices, giving 8 input points in total, and the output is the trilinearly weighted sum:

  $$
  y = \sum_{d \in \{0,1\}} \sum_{h \in \{0,1\}} \sum_{w \in \{0,1\}} \lambda_{d}\lambda_{h}\lambda_{w} \times x[\mathrm{src}_{d}, \mathrm{src}_{h}, \mathrm{src}_{w}]
  $$

  where $\lambda_{0} = 1 - \lambda$ and $\lambda_{1} = \lambda$ are the linear interpolation weights of each axis. The difference between output_size mode and scales mode lies only in the source of scale: the former divides the input size by the output size, and the latter takes the reciprocal of the corresponding element in scales.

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
      <td>Input Tensor. It has five dimensions with shape [N, C, D, H, W]. It is the input x in the formula.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>NCDHW</td>
    </tr>
    <tr>
      <td>output_size</td>
      <td>Attr</td>
      <td>A list of integers. The default value is an empty list. It contains three elements (output_depth, output_height, output_width) and specifies the D/H/W dimensions of the output Tensor, corresponding to the output size O in the formula. It is mutually exclusive with scales; only one of them can be specified.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scales</td>
      <td>Attr</td>
      <td>A list of floats. The default value is an empty list. It contains three elements (scale_depth, scale_height, scale_width) and scales the D/H/W dimensions proportionally, corresponding to s in the formula. It is mutually exclusive with output_size; only one of them can be specified.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>Attr</td>
      <td>A boolean value. The default value is false. If it is true, the center points of the corner pixels of the input and output Tensors are aligned, preserving the values at the corner pixels, corresponding to the branch where scale takes `(I-1)/(O-1)` in the formula.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output Tensor. It has five dimensions with shape [N, C, output_depth, output_height, output_width] (output_size mode) or [N, C, floor(D*s_d), floor(H*s_h), floor(W*s_w)] (scales mode). It is the output y in the formula.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>NCDHW</td>
    </tr>
  </tbody></table>

## Constraints

- Every dimension of x must be greater than 0, otherwise the operator reports an error.
- The three elements of output_size (or scales) must all be positive, and in scales mode floor(input_size[i+2]*scales[i]) must equal the corresponding dimension of the output shape, otherwise the operator reports an error.
- The behavior on non-contiguous input Tensors is undefined. Converting the input to a contiguous Tensor before invocation is recommended.

## Invocation Description

| Invocation Method | Invocation Sample | Description |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| Graph mode invocation | [test_geir_upsample_trilinear3d](examples/test_geir_upsample_trilinear3d.cpp) | Invoke the UpsampleTrilinear3d operator by constructing a graph with the [operator IR](op_graph/upsample_trilinear3d_proto.h). |
