# GIoU

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                     |     √    |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |     √     |
| <term>Atlas推理系列产品</term>                               |     ×     |
| <term>Atlas训练系列产品</term>                               |     √     |

## 功能说明

- 算子功能：计算Generalized Intersection over Union (GIoU)度量。给定逐对配对的预测框bboxes与真实框gtboxes，输出广义交并比度量值（非loss），取值范围[-1, 1]。训练链路中与反向算子GIoUGrad配对使用（1 - GIoU为GIoU损失）。

- 计算公式：

  $$
  overlap = \frac{I}{D + \epsilon} - \frac{Ac - D}{Ac + \epsilon}, \quad \epsilon = 10^{-9}
  $$

  其中I为交面积，Ac为最小闭合框面积；D为分母面积：mode="iou"时为并集
  $U = A_b + A_g - I$，mode="iof"时为前景面积$A_g$。分母eps与反向算子
  g_io_u_grad一致（对齐torchvision generalized_box_iou_loss(eps=1e-9)）。

- 实现说明：kernel由PyPTO（pypto_pro DSL）编写（op_kernel/g_io_u.py），
  经enable_pypto_kernel走opc离线编译交付；fp16输入在kernel入口扩为
  fp32计算，出口round-to-nearest-even回fp16。

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>bboxes</td>
      <td>输入</td>
      <td>预测框坐标，2D Tensor，shape=(4, N)，行优先。trans=true时行序为 [x,y,w,h]（中心+宽高），trans=false时行序为 [x1,y1,x2,y2]（角点）。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gtboxes</td>
      <td>输入</td>
      <td>真实框坐标，2D Tensor，shape=(4, M)，行序同bboxes。仅支持M=N（is_cross=false，逐对配对）。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>overlap</td>
      <td>输出</td>
      <td>GIoU度量值，2D Tensor，shape=(1, N)，取值范围[-1, 1]。1 - GIoU由调用方组合为损失。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>trans</td>
      <td>属性</td>
      <td>Bool类型。true表示xywh（中心+宽高）格式，false表示xyxy（角点）格式。默认值：false。</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_cross</td>
      <td>属性</td>
      <td>Bool类型。false时M=N（一对一配对），true时为交叉计算。默认值：true。当前仅支持is_cross=false，调用时需显式设置为false。</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mode</td>
      <td>属性</td>
      <td>String类型。"iou"表示分母取并集面积，"iof"表示分母取gt前景面积。默认值："iou"。</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 当前仅支持is_cross=false（M=N，逐对配对）。is_cross默认值为true，调用时需显式设置为false，否则算子执行失败。
- mode支持"iou"与"iof"。
- 仅支持float16/float32，且两输入dtype必须一致（infershape与tiling均会校验，混用或非法dtype报错）。
- 支持空tensor（N=0时输出(1,0)）；N!=M仍报错。
- 输入必须为2D且首维为4（rank/首维非法在图编译期报错）。
- 特殊值输入行为未定义/不支持：坐标含NaN/Inf等非有限值时的输出结果不做定义、不做保证，调用方应自行过滤特殊值输入。
- 需要连续tensor（非连续tensor会自动contiguous）。
- float16输入时内部提升至float32计算，保证精度。

## 调用说明

| 调用方式   | 样例代码 | 说明  |
| ------------ | ------------ | ------------ |
| 图模式调用 | [test_geir_g_io_u.cpp](./examples/test_geir_g_io_u.cpp) | 通过[算子IR](./op_graph/g_io_u_proto.h)构图方式调用GIoU算子 |
