# UpsampleTrilinear3dGrad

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

- 算子功能：计算UpsampleTrilinear3d的反向梯度，将上采样后的梯度按三线性插值权重散射回原始分辨率。

- 计算公式：

  正向算子按输出坐标$i$映射输入采样坐标（见UpsampleTrilinear3d），本算子为其转置：对grad_output的每个坐标$(o_d, o_h, o_w)$，先按正向公式求出相邻的两个输入索引及对应权重，然后将grad_output该点的值按权重散射累加到8个相邻输入位置。以D轴为例（H轴、W轴对称），输出坐标$o$映射到的输入采样坐标为：

  $$
  \mathrm{src}_{o} =
  \begin{cases}
  \mathrm{scale} \times o, & \text{align\_corners=true} \\
  \mathrm{scale} \times (o + 0.5) - 0.5, & \text{其他（默认）}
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

  其中，$I$为该轴的原始输入尺寸（即本算子输出的尺寸），$O$为该轴的上采样尺寸（即grad_output的尺寸）。采样坐标向下取整得到相邻的两个输入索引$\mathrm{src}_{0}$、$\mathrm{src}_{1}$（上界截断到$I-1$），对应权重为$\lambda_{0} = 1 - \lambda$、$\lambda_{1} = \lambda$（$\lambda = \mathrm{src}_{o} - \mathrm{src}_{0}$）；采样坐标小于0时按0处理；当$I = O$时直接取$\mathrm{src}_{0} = \mathrm{src}_{1} = o$、$\lambda_{0} = 1$。每个grad_output元素按三轴权重的乘积散射到8个相邻输入位置并累加：

  $$
  y[\mathrm{src}_{d}, \mathrm{src}_{h}, \mathrm{src}_{w}] \mathrel{+}= \lambda_{d}\lambda_{h}\lambda_{w} \times g[o_d, o_h, o_w]
  $$

  对全部$(o_d, o_h, o_w)$遍历累加后即得梯度输出y。FLOAT16输入在FLOAT域累加后回写，避免半精度累加误差。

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
      <td>grad_output</td>
      <td>输入</td>
      <td>输入Tensor，5-D，shape为[N, C, D', H', W']（上采样后的梯度）。公式中的输入g。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>NCDHW</td>
    </tr>
    <tr>
      <td>input_size</td>
      <td>属性</td>
      <td>listInt，必填。含5个元素[N, C, D, H, W]，指定原始输入（即输出y）的shape，对应公式中的输入尺寸I。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output_size</td>
      <td>属性</td>
      <td>listInt，默认为空。含3个元素（D'、H'、W'），须与grad_output的D/H/W维一致，对应公式中的输出尺寸O。与scales互斥。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scales</td>
      <td>属性</td>
      <td>listFloat，默认为空。含3个元素，须满足floor(input_size[i+2]*scales[i])==grad_output_shape[i+2]，对应公式中的s。与output_size互斥。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>属性</td>
      <td>bool，默认为false。须与正向UpsampleTrilinear3d的取值一致，对应公式中scale取`(I-1)/(O-1)`的分支。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出Tensor，5-D，shape由input_size决定。公式中的输出y。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>NCDHW</td>
    </tr>
  </tbody></table>

## 约束说明

- align_corners须与正向UpsampleTrilinear3d的取值一致，否则梯度与正向不匹配。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| 图模式调用 | [test_geir_upsample_trilinear3d_grad](examples/test_geir_upsample_trilinear3d_grad.cpp) | 通过[算子IR](op_graph/upsample_trilinear3d_grad_proto.h)构图方式调用UpsampleTrilinear3dGrad算子。 |
