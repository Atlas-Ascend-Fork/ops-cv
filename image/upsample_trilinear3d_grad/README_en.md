# UpsampleTrilinear3dGrad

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

- Operator function: This operator computes the gradient of UpsampleTrilinear3d, scattering the upsampled gradient back to the original resolution by the trilinear interpolation weights.

- Calculation formula:

  The forward operator maps output coordinate $i$ to a source sampling coordinate (see UpsampleTrilinear3d); this operator is its transpose: for each coordinate $(o_d, o_h, o_w)$ of grad_output, it first computes the two adjacent input indices and their weights by the forward formula, then scatters the grad_output value at that point onto the 8 adjacent input positions with the weights and accumulates. Taking the D axis as an example (the H and W axes are symmetric), the source sampling coordinate mapped from output coordinate $o$ is:

  $$
  \mathrm{src}_{o} =
  \begin{cases}
  \mathrm{scale} \times o, & \text{align\_corners=true} \\
  \mathrm{scale} \times (o + 0.5) - 0.5, & \text{otherwise (default)}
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

  Here, $I$ is the original input size of the axis (that is, the output size of this operator) and $O$ is the upsampled size of the axis (that is, the size of grad_output). The sampling coordinate is rounded down to obtain two adjacent input indices $\mathrm{src}_{0}$ and $\mathrm{src}_{1}$ (the upper bound is clamped to $I-1$), with weights $\lambda_{0} = 1 - \lambda$ and $\lambda_{1} = \lambda$ ($\lambda = \mathrm{src}_{o} - \mathrm{src}_{0}$); a sampling coordinate smaller than 0 is treated as 0; when $I = O$, $\mathrm{src}_{0} = \mathrm{src}_{1} = o$ and $\lambda_{0} = 1$ directly. Each grad_output element is scattered onto the 8 adjacent input positions with the product of the three-axis weights and accumulated:

  $$
  y[\mathrm{src}_{d}, \mathrm{src}_{h}, \mathrm{src}_{w}] \mathrel{+}= \lambda_{d}\lambda_{h}\lambda_{w} \times g[o_d, o_h, o_w]
  $$

  Iterating and accumulating over all $(o_d, o_h, o_w)$ gives the gradient output y. FLOAT16 inputs are accumulated in the FLOAT domain and written back, avoiding half-precision accumulation error.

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
      <td>grad_output</td>
      <td>Input</td>
      <td>Input Tensor, 5-D with shape [N, C, D', H', W'] (the upsampled gradient). It is the input g in the formula.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>NCDHW</td>
    </tr>
    <tr>
      <td>input_size</td>
      <td>Attr</td>
      <td>A list of integers (required). It contains five elements [N, C, D, H, W] and specifies the shape of the original input (that is, the output y), corresponding to the input size I in the formula.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_size</td>
      <td>Attr</td>
      <td>A list of integers. The default value is an empty list. It contains three elements (D', H', W') and must match the D/H/W dimensions of grad_output, corresponding to the output size O in the formula. It is mutually exclusive with scales.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scales</td>
      <td>Attr</td>
      <td>A list of floats. The default value is an empty list. It contains three elements and must satisfy floor(input_size[i+2]*scales[i]) == grad_output_shape[i+2], corresponding to s in the formula. It is mutually exclusive with output_size.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>Attr</td>
      <td>A boolean value. The default value is false. It must be the same as the value used in the forward UpsampleTrilinear3d, corresponding to the branch where scale takes `(I-1)/(O-1)` in the formula.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output Tensor, 5-D with shape given by input_size. It is the output y in the formula.</td>
      <td>FLOAT16, FLOAT, DOUBLE</td>
      <td>NCDHW</td>
    </tr>
  </tbody></table>

## Constraints

- align_corners must be the same as the value used in the forward UpsampleTrilinear3d, otherwise the gradient does not match the forward operator.

## Invocation Description

| Invocation Method | Invocation Sample | Description |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| Graph mode invocation | [test_geir_upsample_trilinear3d_grad](examples/test_geir_upsample_trilinear3d_grad.cpp) | Invoke the UpsampleTrilinear3dGrad operator by constructing a graph with the [operator IR](op_graph/upsample_trilinear3d_grad_proto.h). |
