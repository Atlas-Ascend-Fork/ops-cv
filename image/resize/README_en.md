# Resize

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

- Operator function: scales the H and W spatial dimensions of a 4D input tensor using nearest, linear, or cubic interpolation, and outputs a tensor of the specified size. This directory provides the AI CPU implementation of the operator; the operator prototype is registered in the CANN built-in IR, and the graph optimization fusion rule is described in [op_graph/fusion_pass](./op_graph/fusion_pass).

## Parameter Description

| Parameter name | Input/Output/Attr | Description | Data type | Data format |
|-----|----------|------|------|------|
| x   | Input       | A 4D tensor, with the shape (batch, channel, height, width). | INT8, UINT8, INT16, UINT16, INT32, INT64, FLOAT16, FLOAT, DOUBLE | NCHW |
| roi | Optional input   | A 1D FLOAT tensor. It takes effect only when coordinate_transformation_mode is "tf_crop_and_resize", which is not supported by this implementation. | FLOAT16, FLOAT, DOUBLE | ND |
| scales | Optional input | A 1D FLOAT tensor of scaling factors along each dimension; not used by this implementation, the scaling ratio is determined by sizes. | FLOAT | ND |
| sizes | Optional input | Sizes of each dimension of the output tensor, with a length of 4, where the 2nd and 3rd elements represent the output height and width respectively. | INT32, INT64 | ND |
| coordinate_transformation_mode | Optional attr | Coordinate transformation mode. Supports "pytorch_half_pixel" and "align_corners". The default value is "half_pixel". | STRING | - |
| cubic_coeff_a | Optional attr | Cubic interpolation coefficient. It takes effect only when mode is "cubic". Supports -0.75 and -0.5. The default value is -0.75. | FLOAT | - |
| exclude_outside | Optional attr | Whether to exclude sampling points outside the tensor. The default value is 0. Not used by this implementation. | INT | - |
| extrapolation_value | Optional attr | Extrapolation value. The default value is 0.0. Not used by this implementation. | FLOAT | - |
| mode | Optional attr | Interpolation mode: "nearest", "linear", or "cubic". The default value is "nearest". | STRING | - |
| nearest_mode | Optional attr | Rounding mode for nearest interpolation: "round_prefer_floor", "round_prefer_ceil", "floor", or "ceil". The default value is "round_prefer_floor". | STRING | - |
| y   | Output       | A 4D tensor, with the shape determined by sizes and the same data type as the input x. | INT8, UINT8, INT16, UINT16, INT32, INT64, FLOAT16, FLOAT, DOUBLE | NCHW |

## Constraints

- The input x must be a 4D NCHW tensor, and height and width must be greater than 0.
- sizes must be a 1D tensor with a length of 4, and the output height and width must be in the range (0, 100000).
- The linear and cubic modes do not support integer inputs (INT8, INT16, INT32, INT64, UINT8).
- coordinate_transformation_mode supports only "pytorch_half_pixel" and "align_corners".

## Invocation Description

| Invocation Method | Invocation Sample | Description |
|--------------|--------|------|
| Kernel unit test | [test_resize](./tests/ut/op_kernel_aicpu/test_resize.cpp) | Verification cases for the AI CPU kernel, including A/B precision comparison against the pre-migration implementation. |
