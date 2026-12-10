# ResizeTrilinear

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：使用三线性插值（trilinear interpolation）将输入5-D Tensor调整到指定的新深度、新高度和新宽度。

- 计算公式：

  以D轴为例（H轴、W轴对称），输出坐标$i$映射到的输入采样坐标为：

  $$
  \mathrm{src}_{i} =
  \begin{cases}
  \mathrm{scale} \times i, & \text{align\_corners=true} \\
  \mathrm{scale} \times (i + 0.5) - 0.5, & \text{half\_pixel\_centers=true} \\
  \mathrm{scale} \times i, & \text{其他}
  \end{cases}
  $$

  其中缩放系数$\mathrm{scale}$为：

  $$
  \mathrm{scale} =
  \begin{cases}
  \dfrac{I - 1}{O - 1}, & \text{align\_corners=true且}O > 1 \\
  \dfrac{I}{O}, & \text{其他}
  \end{cases}
  $$

  其中，$I$为该轴的输入尺寸，$O$为该轴的输出尺寸。采样坐标向下取整得到相邻的两个输入索引$\mathrm{src}_{0}$、$\mathrm{src}_{1}$（上界截断到$I-1$），两索引之间的插值权重为$\lambda = \mathrm{src}_{i} - \mathrm{src}_{0}$；采样坐标小于0时按0处理。D、H、W三轴各取相邻两个索引共8个输入点，按三线性加权求和得到输出：

  $$
  y = \sum_{d \in \{0,1\}} \sum_{h \in \{0,1\}} \sum_{w \in \{0,1\}} \lambda_{d}\lambda_{h}\lambda_{w} \times x[\mathrm{src}_{d}, \mathrm{src}_{h}, \mathrm{src}_{w}]
  $$

  其中，$\lambda_{0} = 1 - \lambda$、$\lambda_{1} = \lambda$为各轴的线性插值权重。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 170px">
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
      <td>x</td>
      <td>输入</td>
      <td>输入Tensor，5-D，支持格式为NCDHW或NDHWC。公式中的输入x。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>NCDHW、NDHWC</td>
    </tr>
    <tr>
      <td>size</td>
      <td>输入</td>
      <td>一维Tensor，包含3个元素（new_depth、new_height、new_width），指定输出Tensor的D、H、W维大小，对应公式中的输出尺寸O。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>属性</td>
      <td>bool类型，默认为false。若为true，输入和输出Tensor的8个角像素中心对齐，保留角像素处的值，对应公式中scale取`(I-1)/(O-1)`的分支。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>half_pixel_centers</td>
      <td>属性</td>
      <td>bool类型，默认为false。若为true，按半像素中心方式计算采样坐标，对应公式中src<sub>i</sub>取`scale*(i+0.5)-0.5`的分支。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出Tensor，5-D，shape为[batch, channels, new_depth, new_height, new_width]（NCDHW）或[batch, new_depth, new_height, new_width, channels]（NDHWC）。公式中的输出y。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>NCDHW、NDHWC</td>
    </tr>
  </tbody></table>

## 约束说明

- x、y的每个维度大小必须大于0，否则算子拦截报错。
- 输入非连续Tensor时行为未定义，建议调用前转换为连续Tensor。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| 图模式调用 | [test_geir_resize_trilinear](./examples/test_geir_resize_trilinear.cpp) | 通过[算子IR](./op_graph/resize_trilinear_proto.h)构图方式调用ResizeTrilinear算子。 |
