# SyncResizeBilinearV2

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :---- | :----: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

- Operator function: Resizes an image to a specified size using bilinear interpolation.
- This operator targets image sharding (sync) scenarios. The computation semantics are as follows:
  - **Scale is computed from global dimensions**: `ori` is taken from `ori_image_size` (defaults to the actual H and W of x), and `out` is taken from the `size` tensor (`size` is a required input). When `align_corners=true` and out>1, scale=(ori-1)/(out-1); otherwise scale=ori/out. When the same image is sharded across multiple devices, all shards use the same global scale, so the interpolation results are globally consistent.
  - **No sharding in the height direction** (outH == sizeH and inH == oriH); the local H is the global H.
  - **Window offset applied in the width direction** (`src_start_w` / `dst_start_w`): y(n,h,w) = bilinear(x, src_w = src_fp - src_start_w), where:
    - when `half_pixel_centers=true`, src_fp = (w + dst_start_w + 0.5)·scaleW - 0.5 (negative values are clamped to 0);
    - otherwise, src_fp = (w + dst_start_w)·scaleW;
  - when both src_start_w and dst_start_w are 0, the behavior is the same as ResizeBilinearV2;
  - **Output is a local window**: the H and W of y are determined by `split_size`. When valid (2 elements), y=[n,c,splitH,splitW]; when absent ({}), it falls back to [sizeH,sizeW] of `size` (full-width output). `dst_start_w` specifies the W start of this local window in the global output, and must satisfy splitH==sizeH and dst_start_w+splitW≤sizeW.

- Formula:

  Assume four points $Q_{11}(x_1, y_1), Q_{12}(x_1, y_2), Q_{21}(x_2, y_1), Q_{22}(x_2, y_2)$ are known in x. Interpolate the data as follows to obtain the value at a point $P(a, b)$ in y.

  $$
  f(R_1) = \frac{x_2 - a}{x_2 - x_1}f(Q_{11}) + \frac{a - x_1}{x_2 - x_1}f(Q_{21})
  $$

  $$
  f(R_2) = \frac{x_2 - a}{x_2 - x_1}f(Q_{12}) + \frac{a - x_1}{x_2 - x_1}f(Q_{22})
  $$

  $$
  f(P) = \frac{y_2 - b}{y_2 - y_1}f(R_{1}) + \frac{b - y_1}{y_2 - y_1}f(R_{2})
  $$

## Parameter Description

| Parameter | Input/Output/Attr | Description | Data Type | Format |
| :---- | :---- | :---- | :---- | :---- |
| x | Input | Four-dimensional input image tensor, corresponding to x in the formula. Supported formats: NCHW and NHWC. | FLOAT32 | NCHW, NHWC |
| size | Input | Height and width of the output image. | INT32 | ND |
| ori_image_size | Optional attr | (H, W) dimensions of the global image in sharded-input scenarios, used to compute the scale from global dimensions. Defaults to {}, which means the actual H and W of x. | LIST_INT | - |
| split_size | Optional attr | (H, W) dimensions [splitH, splitW] of the local output window. Defaults to {}, which means full-width output. For details, see "Output is a local window" in Function Description. | LIST_INT | - |
| src_start_w | Optional attr | W start offset of the local window of the sharded input in the global source image. Defaults to 0. | INT | - |
| dst_start_w | Optional attr | W start offset of the local output window in the global output image. Defaults to 0. | INT | - |
| align_corners | Optional attr | When true, aligns the centers of the four corner pixels of the input and output images. Defaults to false. | BOOL | - |
| half_pixel_centers | Optional attr | When true, samples using half-pixel center coordinates. It cannot be true at the same time as align_corners. Defaults to false. | BOOL | - |
| y | Output | Image after bilinear interpolation, corresponding to y in the formula. Its data type and format are the same as those of x. | FLOAT32 | NCHW, NHWC |

## Constraints

- `align_corners` and `half_pixel_centers` cannot both be true.
- The data type of output y must be the same as that of input x.
- x and y must have the same data format: NCHW or NHWC.
- `src_start_w` and `dst_start_w` must be non-negative. When `ori_image_size` is provided, oriH==inH and src_start_w+inW≤oriW must be satisfied. The value of the `size` tensor must satisfy sizeH==outH and dst_start_w+outW≤sizeW (outH/outW are the local output height and width; for details, see "Output is a local window" in Function Description). Otherwise, the operator returns a failure.

## Invocation Description

| Method | Example | Description |
| :---- | :---- | :---- |
| GE graph mode | [test_geir_sync_resize_bilinear_v2.cpp](examples/test_geir_sync_resize_bilinear_v2.cpp) | Build a graph using the [operator IR](op_graph/sync_resize_bilinear_v2_proto.h) to call the SyncResizeBilinearV2 operator. |
