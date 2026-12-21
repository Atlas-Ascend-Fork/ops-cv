# DIoU

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :------: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

- 算子功能：计算两个边界框之间的距离交并比度量（Distance-IoU）。在IoU基础上减去中心点归一化距离惩罚，输出取值大致落在`[-1, 1]`。
- 计算公式：

  $$
  DIoU = \frac{inter}{den} - \frac{\rho^2}{c^2}
  $$

  其中：
  - `inter`为两框交集面积；
  - `den`在`mode="iou"`时为并集面积`area1 + area2 - inter`，在`mode="iof"`时为真实框面积`area2`；
  - $\rho^2 = \frac{(x_1+x_2-(gx_1+gx_2))^2}{4} + \frac{(y_1+y_2-(gy_1+gy_2))^2}{4}$ 为中心点距离平方；
  - $c^2 = c_w^2 + c_h^2$ 为最小闭包框对角线平方。
  - 数值稳定性常数`eps=1e-9`加在并集、iof分母与`c^2`上；其中并集与`c^2`的eps加法位置与本仓反向算子[DIoUGrad](../d_io_u_grad/README.md)一致。

- 输出为DIoU度量本身，而非`1 - DIoU`（与`torchvision.ops.distance_box_iou_loss`的loss相差一次`1 - x`）。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| bboxes | 输入 | 预测框，2D Tensor，shape `(4, N)`。`trans=false`时4个值为`[x1, y1, x2, y2]`，`trans=true`时为`[cx, cy, w, h]` | FLOAT16、FLOAT | ND |
| gtboxes | 输入 | 真实框，2D Tensor，shape `(4, M)`，格式同上 | FLOAT16、FLOAT | ND |
| overlap | 输出 | DIoU值，2D Tensor，shape `(1, N)`，dtype同输入 | FLOAT16、FLOAT | ND |
| trans | 属性 | `false`：`[x1, y1, x2, y2]`；`true`：`[cx, cy, w, h]`。默认`false` | BOOL | - |
| is_cross | 属性 | 当前仅支持`false`（第i个预测框与第i个真实框一一配对，要求N==M）。默认`true`，调用时必须显式传`false` | BOOL | - |
| mode | 属性 | `"iou"`：`inter/union`；`"iof"`：`inter/gtbox_area`。默认`"iou"` | STRING | - |

## 约束说明

- 两个输入必须是2D Tensor，首维为4，且数量相等（N == M）。
- 两个输入dtype必须一致，仅支持float16 / float32；kernel内部统一用float32计算，结果按输入dtype回写。
- `is_cross`仅支持`false`：传`true`时tiling阶段直接报错。
- `mode`仅支持`iou` / `iof`，其他取值报参数错误。
- 坐标需满足`x1 < x2`、`y1 < y2`（`trans=true`时宽高为正），由调用方保证，算子内部不做运行时校验。
- N == 0时正常返回，输出shape `(1, 0)`，不执行计算。

## 调用说明

| 调用方式   | 样例代码 | 说明  |
| ------------ | ------------ | ------------ |
| 图模式调用 | [test_geir_d_io_u.cpp](./examples/test_geir_d_io_u.cpp) | 通过[算子IR](./op_graph/d_io_u_proto.h)构图方式调用DIoU算子 |
