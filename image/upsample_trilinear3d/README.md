# UpsampleTrilinear3d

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

- 算子功能：使用三线性插值（trilinear interpolation）对输入5-D Tensor进行上采样，按output_size或scales指定输出尺寸。

- 计算公式：

  以D轴为例（H轴、W轴对称），输出坐标$i$映射到的输入采样坐标为：

  $$
  \mathrm{src}_{i} =
  \begin{cases}
  \mathrm{scale} \times i, & \text{align\_corners=true} \\
  \mathrm{scale} \times (i + 0.5) - 0.5, & \text{其他（默认）}
  \end{cases}
  $$

  其中缩放系数$\mathrm{scale}$为：

  $$
  \mathrm{scale} =
  \begin{cases}
  \dfrac{I - 1}{O - 1}, & \text{align\_corners=true且}O > 1 \\
  \dfrac{I}{O}, & \text{output\_size模式} \\
  \dfrac{1}{s}, & \text{scales模式（}s\text{为对应轴的scale）}
  \end{cases}
  $$

  其中，$I$为该轴的输入尺寸，$O$为该轴的输出尺寸。采样坐标向下取整得到相邻的两个输入索引$\mathrm{src}_{0}$、$\mathrm{src}_{1}$（上界截断到$I-1$），两索引之间的插值权重为$\lambda = \mathrm{src}_{i} - \mathrm{src}_{0}$；采样坐标小于0时按0处理；当$O = I$时直接取$\mathrm{src}_{0} = \mathrm{src}_{1} = i$、$\lambda = 0$。D、H、W三轴各取相邻两个索引共8个输入点，按三线性加权求和得到输出：

  $$
  y = \sum_{d \in \{0,1\}} \sum_{h \in \{0,1\}} \sum_{w \in \{0,1\}} \lambda_{d}\lambda_{h}\lambda_{w} \times x[\mathrm{src}_{d}, \mathrm{src}_{h}, \mathrm{src}_{w}]
  $$

  其中，$\lambda_{0} = 1 - \lambda$、$\lambda_{1} = \lambda$为各轴的线性插值权重。output_size模式与scales模式的区别仅在scale的取值来源：前者由输入输出尺寸相除得到，后者直接取scales中对应元素的倒数。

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
      <td>输入Tensor，5-D，shape为[N, C, D, H, W]。公式中的输入x。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>NCDHW</td>
    </tr>
    <tr>
      <td>output_size</td>
      <td>属性</td>
      <td>listInt，默认为空。含3个元素（output_depth、output_height、output_width），指定输出Tensor的D/H/W维大小，对应公式中的输出尺寸O。与scales互斥，只能指定其中一个。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scales</td>
      <td>属性</td>
      <td>listFloat，默认为空。含3个元素（scale_depth、scale_height、scale_width），按比例缩放D/H/W维，对应公式中的s。与output_size互斥，只能指定其中一个。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>属性</td>
      <td>bool，默认为false。若为true，输入和输出Tensor的角像素中心点对齐，保留角像素处的值，对应公式中scale取`(I-1)/(O-1)`的分支。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出Tensor，5-D，shape为[N, C, output_depth, output_height, output_width]（output_size模式）或[N, C, floor(D*s_d), floor(H*s_h), floor(W*s_w)]（scales模式）。公式中的输出y。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>NCDHW</td>
    </tr>
  </tbody></table>

## 约束说明

- x的每个维度大小必须大于0，否则算子拦截报错。
- output_size（或scales）的3个元素必须均为正数，且满足floor(input_size[i+2]*scales[i])等于输出shape对应维度（scales模式），否则算子拦截报错。
- 输入非连续Tensor时行为未定义，建议调用前转换为连续Tensor。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| 图模式调用 | [test_geir_upsample_trilinear3d](examples/test_geir_upsample_trilinear3d.cpp) | 通过[算子IR](op_graph/upsample_trilinear3d_proto.h)构图方式调用UpsampleTrilinear3d算子。 |
