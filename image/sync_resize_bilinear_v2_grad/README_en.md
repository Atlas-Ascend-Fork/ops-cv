# SyncResizeBilinearV2Grad

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :---- | :----: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

Computes the backward gradient of the bilinear resize operator `SyncResizeBilinearV2`. It accumulates the upstream gradient `grads` into the original image dimensions using the forward interpolation weights to produce `y`.

`src_start_w` and `dst_start_w` restore sampling coordinates after width slicing. `original_image` supplies only the output shape and data type; its data is not read.

## Parameter Description

| Parameter | Input/Output/Attr | Description | Data Type | Format |
| :---- | :---- | :---- | :---- | :---- |
| grads | Input | Four-dimensional gradient of the forward resize output. | FLOAT32 | NCHW, NHWC |
| original_image | Input | Original image tensor; its N and C dimensions must match grads. | FLOAT32 | NCHW, NHWC |
| y | Output | Original image gradient, with the same shape, data type and format as original_image. | FLOAT32 | NCHW, NHWC |
| size | Optional attr | Spatial dimensions `[H1, W1]` of grads. Defaults to `[]`, using the actual input shape. | LIST_INT | - |
| ori_image_size | Optional attr | Spatial dimensions `[H0, W0]` of original_image. Defaults to `[]`, using the actual input shape. | LIST_INT | - |
| src_start_w | Optional attr | Width crop offset of the original image. Defaults to `0`. | INT | - |
| dst_start_w | Optional attr | Width crop offset of the resized image. Defaults to `0`. | INT | - |
| align_corners | Optional attr | Aligns the centers of the four corner pixels of the input and output images when `true`. Defaults to `false`. | BOOL | - |
| half_pixel_centers | Optional attr | Samples using half-pixel center coordinates when `true`. Defaults to `false`. | BOOL | - |

## Constraints

- Only FLOAT32 is supported. grads, original_image and y must have the same format.
- At execution time, inputs and output must have determined four-dimensional shapes with positive dimensions. Empty tensors are not supported.
- Nonempty `size` and `ori_image_size` must contain two elements matching the actual H and W dimensions of the corresponding input.
- `align_corners` and `half_pixel_centers` cannot both be `true`.
- Crop offsets and spatial dimensions must allow coordinate arithmetic to fit in int64. Out-of-range combinations are rejected.
- Accumulation uses FP32 with a tolerance of `1e-5` under the stat_rel_err criterion.

## Invocation Description

| Method | Example | Description |
| :---- | :---- | :---- |
| GE graph mode | [test_geir_sync_resize_bilinear_v2_grad](examples/arch35/test_geir_sync_resize_bilinear_v2_grad.cpp) | Build a graph using the [operator IR](op_graph/sync_resize_bilinear_v2_grad_proto.h). |
