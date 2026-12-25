# GridSampler3D

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| --- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | √ |

## Function Description

- Operator function: Samples the input `x` using the normalized three-dimensional coordinates in `grid`. Trilinear and nearest-neighbor interpolation are supported.

- Calculation process:
  1. Map the normalized coordinates in `grid` to input-space coordinates according to `align_corners`.
  2. Apply `padding_mode` to coordinates outside the input.
  3. Sample using `interpolation_mode`, either selecting a nearest neighbor or applying trilinear weights to eight neighboring voxels.

- Calculation formula:

  Before padding, a normalized coordinate component $g$ from `grid` is mapped to the coordinate $p$ on the corresponding axis of `x`. Given axis length $L$, the mapping is:

  $$
  p=\begin{cases}
  \frac{(g+1)(L-1)}{2}, & \mathrm{align\_corners}=\mathrm{true}, \\
  \frac{(g+1)L-1}{2}, & \mathrm{align\_corners}=\mathrm{false}.
  \end{cases}
  $$

## Parameter Description

| Parameter name | Input/Output/Attr | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| x | Input | Five-dimensional input tensor. Its shape is `[N, C, D_in, H_in, W_in]` when `data_format` is `NCDHW`, and `[N, D_in, H_in, W_in, C]` when it is `NDHWC`. The length of the corresponding axis is $L$ in the formula. | FLOAT16, FLOAT, DOUBLE | NCDHW, NDHWC, ND |
| grid | Input | Sampling grid of shape `[N, D_out, H_out, W_out, 3]`. The last dimension stores normalized width, height, and depth coordinates, in that order. A coordinate component corresponds to $g$ in the formula. Its data type and batch dimension are the same as `x`. | FLOAT16, FLOAT, DOUBLE | ND |
| y | Output | Sampling result. Its batch and channel dimensions match `x`, and its spatial dimensions match `grid`. Its data type and format are the same as `x`. | FLOAT16, FLOAT, DOUBLE | NCDHW, NDHWC, ND |
| interpolation_mode | Optional attribute | Interpolation method, either `bilinear` (trilinear) or `nearest`. The default value is `bilinear`. | STRING | - |
| padding_mode | Optional attribute | Padding method, either `zeros`, `border`, or `reflection`. The default value is `zeros`. | STRING | - |
| data_format | Optional attribute | Axis order of the input data, either `NCDHW` or `NDHWC`. The default value is `NCDHW`. | STRING | - |
| align_corners | Optional attribute | When `true`, the normalized endpoints map to the centers of the corner voxels. The value is `true` or `false`, and the default value is `false`. | BOOL | - |

## Constraints

- For input `x`, $D_{in}\times H_{in}\times W_{in}$ must be less than the maximum value of `INT32`.

## Invocation Description

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| aclnn API | [test_aclnn_grid_sampler3_d](../grid_sample/examples/test_aclnn_grid_sampler3_d.cpp) | Calls the GridSampler3D operator through the [aclnnGridSampler3D](../grid_sample/docs/aclnnGridSampler3D_en.md) API. |
| GE graph mode | [test_geir_grid_sampler3_d](examples/test_geir_grid_sampler3_d.cpp) | Calls the GridSampler3D operator by building a graph using the [operator IR](op_graph/grid_sampler3_d_proto.h). |
