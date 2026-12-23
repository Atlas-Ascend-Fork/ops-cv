# DIoU

## Product Support

| Product | Supported |
| :--- | :------: |
| <term>Ascend 960DT products</term> | Yes |
| <term>Ascend 950PR&950DT products</term> | Yes |
| <term>Atlas A3 products</term> | Yes |
| <term>Atlas A2 products</term> | Yes |
| <term>Atlas 200I/500 A2 inference products</term> | No |
| <term>Atlas inference products</term> | Yes |
| <term>Atlas training products</term> | Yes |

## Function Description

Computes the Distance-IoU metric between two sets of boxes: IoU minus a normalized center-distance penalty.

$$
DIoU = \frac{inter}{den} - \frac{\rho^2}{c^2}
$$

- `inter` is the intersection area of the two boxes.
- `den` is the union area (`area1 + area2 - inter`) for `mode="iou"`, or the ground-truth box area (`area2`) for `mode="iof"`.
- $\rho^2 = \frac{(x_1+x_2-(gx_1+gx_2))^2}{4} + \frac{(y_1+y_2-(gy_1+gy_2))^2}{4}$.
- $c^2 = c_w^2 + c_h^2$ is the squared diagonal of the smallest enclosing box.
- `eps = 1e-9` is added to the union, the iof denominator and `c^2`. Its placement on the union and on `c^2` matches that of [DIoUGrad](../d_io_u_grad/README_en.md), the backward operator of DIoU in this repository.

The output is the DIoU metric itself, not `1 - DIoU` (the torchvision loss differs by one `1 - x`).

## Parameter Description

| Name | In/Out/Attr | Description | Dtype | Format |
| :--- | :--- | :--- | :--- | :--- |
| bboxes | Input | Predicted boxes, `(4, N)`. `trans=false`: `[x1, y1, x2, y2]`; `trans=true`: `[cx, cy, w, h]` | FLOAT16, FLOAT | ND |
| gtboxes | Input | Ground-truth boxes, `(4, M)`, same layout | FLOAT16, FLOAT | ND |
| overlap | Output | DIoU values, `(1, N)`, same dtype as input | FLOAT16, FLOAT | ND |
| trans | Attr | `false`: xyxy; `true`: cxcywh. Default `false` | BOOL | - |
| is_cross | Attr | Only `false` supported (one-to-one, N==M). Default `true`; must be explicitly set to `false` | BOOL | - |
| mode | Attr | `"iou"`: inter/union; `"iof"`: inter/gtbox_area. Default `"iou"` | STRING | - |

## Constraints

- Both inputs are 2D with leading dim 4 and equal count (N == M).
- Both inputs share dtype: float16 or float32. Kernel computes in float32 and casts back.
- `is_cross` must be `false`; `true` fails during tiling.
- `mode` must be `iou` or `iof`.
- Coordinates must satisfy `x1 < x2`, `y1 < y2` (positive w/h when `trans=true`); caller's responsibility.
- N == 0 returns `(1, 0)` without computation.

## Invocation Description

| Invocation Method   | Sample Code | Description  |
| ------------ | ------------ | ------------ |
| Graph mode invocation | [test_geir_d_io_u.cpp](./examples/test_geir_d_io_u.cpp) | Call the DIoU operator by constructing a graph in the [operator IR](./op_graph/d_io_u_proto.h) mode |
