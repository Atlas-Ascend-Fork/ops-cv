# PSAMaskGrad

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

Operator function: PSAMaskGrad is the backward operator of PSAMask. It computes the gradient with respect to the input x of the Point-wise Spatial Attention (PSA) attention map generation. The input is the upstream gradient y_grad (whose shape corresponds to the output of PSAMask). For every feature position the operator performs the backward rearrangement of collect (when `psa_type` is 0) or distribute (when `psa_type` is not 0) over the mask window, and outputs the gradient x_grad with respect to x. The operator runs on the AI CPU.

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
      <td>y_grad</td>
      <td>Input</td>
      <td>A 4D tensor of shape [N, h_feature\*w_feature, h_feature, w_feature], the upstream gradient.</td>
      <td>FLOAT16, FLOAT, DOUBLE, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x_grad</td>
      <td>Output</td>
      <td>A 4D tensor of shape [N, h_mask\*w_mask, h_feature, w_feature], the computed gradient with respect to x. Its data type is the same as y_grad.</td>
      <td>Same as y_grad</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>psa_type</td>
      <td>Attr</td>
      <td>Required attribute, the backward rearrangement mode: 0 performs the backward of collect, any other value performs the backward of distribute.</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num</td>
      <td>Attr</td>
      <td>Required attribute, the batch size of input y_grad. Must be greater than 0.</td>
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

- The input y_grad must be a 4D tensor whose remaining dimensions equal h_feature\*w_feature, h_feature, w_feature; the output x_grad must have dimensions num, h_mask\*w_mask, h_feature, w_feature.
- The attributes h_feature and w_feature must be greater than 0. A value equal to or less than 0 results in a parameter check failure.
- The kernel does not validate the values of h_mask or w_mask. A value not greater than 0 does not trigger an error, and the output is not guaranteed to be correct.
- A negative attribute num does not trigger an error and the output is not guaranteed to be correct. A num equal to 0 results in a parameter check failure.
- The data type of y_grad and x_grad must be identical. The current kernel supports FLOAT16, FLOAT, DOUBLE, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32 and UINT64; other data types (for example the COMPLEX types) result in a parameter check failure.
- Mask positions not covered by any window are not written in x_grad, so the output buffer must be initialized to 0 by the caller.
- Dynamic shape is supported on the first dimension (N).

## Invocation Description

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| Graph mode invocation | [test_geir_psa_mask_grad](./examples/test_geir_psa_mask_grad.cpp)   | Call the PSAMaskGrad operator by building a graph through [operator IR](./op_graph/psa_mask_grad_proto.h). |
