# PSAMask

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

Operator function: the PSAMask operator generates the attention map of Point-wise Spatial Attention (PSA). The input is the global attention map produced by upstream computing. For every feature position the operator performs a collect (when `psa_type` is 0) or a distribute (when `psa_type` is not 0) rearrangement over the mask window, and outputs the pixel-wise global attention map. The operator runs on the AI CPU.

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
      <td>x</td>
      <td>Input</td>
      <td>A 4D tensor of shape [N, h_mask\*w_mask, h_feature, w_feature], the global attention map produced by upstream computing.</td>
      <td>FLOAT16, FLOAT, DOUBLE, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>A 4D tensor of shape [N, h_feature\*w_feature, h_feature, w_feature], the generated pixel-wise global attention map. Its data type is the same as x.</td>
      <td>Same as x</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>psa_type</td>
      <td>Attr</td>
      <td>Required attribute, the attention map generation mode: 0 performs collect, any other value performs distribute.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num</td>
      <td>Attr</td>
      <td>Required attribute, the batch size of input x. Must be greater than 0.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>h_feature</td>
      <td>Attr</td>
      <td>Required attribute, the height of the input feature map. Must be greater than 0.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>w_feature</td>
      <td>Attr</td>
      <td>Required attribute, the width of the input feature map. Must be greater than 0.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>h_mask</td>
      <td>Attr</td>
      <td>Required attribute, the height of the over-completed map. Must be greater than 0.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>w_mask</td>
      <td>Attr</td>
      <td>Required attribute, the width of the over-completed map. Must be greater than 0.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>half_h_mask</td>
      <td>Attr</td>
      <td>Required attribute, the offset along the height of the over-completed map (usually half of h_mask).</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>half_w_mask</td>
      <td>Attr</td>
      <td>Required attribute, the offset along the width of the over-completed map (usually half of w_mask).</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- The input x must be a 4D tensor whose first dimension equals the attribute num and whose remaining dimensions equal h_mask\*w_mask, h_feature, w_feature; the output y must have dimensions num, h_feature\*w_feature, h_feature, w_feature.
- The attributes h_feature and w_feature must be greater than 0. A value equal to or less than 0 results in a parameter check failure.
- The kernel does not validate the values of h_mask or w_mask. A value not greater than 0 does not trigger an error, and the output is not guaranteed to be correct.
- A negative attribute num does not trigger an error and the output is not guaranteed to be correct. A num equal to 0 results in a parameter check failure.
- The data type of x and y must be identical. The current kernel supports FLOAT16, FLOAT, DOUBLE, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32 and UINT64; other data types (for example the COMPLEX types) result in a parameter check failure.
- Dynamic shape is supported on the first dimension (N).

## Invocation Description

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph mode invocation | [test_geir_psa_mask](./examples/test_geir_psa_mask.cpp)   | Call the PSAMask operator by building a graph through [operator IR](./op_graph/psa_mask_proto.h). |
