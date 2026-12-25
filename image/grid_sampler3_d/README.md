# GridSampler3D

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

- 算子功能：根据`grid`提供的归一化三维坐标对输入`x`采样，支持三线性插值和最近邻插值。

- 计算流程：
  1. 根据`align_corners`将`grid`中的归一化坐标映射到输入空间坐标。
  2. 对超出输入范围的坐标按`padding_mode`处理。
  3. 按`interpolation_mode`选择最近邻采样，或对相邻的八个体素进行三线性加权，得到输出值。

- 计算公式：

  在填充处理前，`grid`的归一化坐标分量$g$映射到`x`的对应轴坐标$p$。设该轴长度为$L$，映射公式为：

  $$
  p=\begin{cases}
  \frac{(g+1)(L-1)}{2}, & \mathrm{align\_corners}=\mathrm{true}, \\
  \frac{(g+1)L-1}{2}, & \mathrm{align\_corners}=\mathrm{false}.
  \end{cases}
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 五维输入张量。`data_format`为`NCDHW`时形状为`[N, C, D_in, H_in, W_in]`，为`NDHWC`时形状为`[N, D_in, H_in, W_in, C]`。对应轴的长度为公式中的$L$。 | FLOAT16、FLOAT、DOUBLE | NCDHW、NDHWC、ND |
| grid | 输入 | 采样网格，形状为`[N, D_out, H_out, W_out, 3]`。最后一维依次存放宽度、高度、深度方向的归一化坐标，坐标分量对应公式中的$g$。数据类型及批次维与`x`一致。 | FLOAT16、FLOAT、DOUBLE | ND |
| y | 输出 | 采样结果，批次和通道维与`x`一致，空间维与`grid`一致。数据类型和数据格式与`x`一致。 | FLOAT16、FLOAT、DOUBLE | NCDHW、NDHWC、ND |
| interpolation_mode | 可选属性 | 插值方式，支持`bilinear`（三线性）和`nearest`（最近邻），默认值为`bilinear`。 | STRING | - |
| padding_mode | 可选属性 | 填充方式，支持`zeros`（补零）、`border`（使用边界值）和`reflection`（反射），默认值为`zeros`。 | STRING | - |
| data_format | 可选属性 | 输入数据的轴序，支持`NCDHW`和`NDHWC`，默认值为`NCDHW`。 | STRING | - |
| align_corners | 可选属性 | 为`true`时，归一化坐标的两个端点对应角点体素的中心。取值为`true`或`false`，默认值为`false`。 | BOOL | - |

## 约束说明

- 输入`x`的$D_{in}\times H_{in}\times W_{in}$必须小于`INT32`的最大值。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| aclnn API | [test_aclnn_grid_sampler3_d](../grid_sample/examples/test_aclnn_grid_sampler3_d.cpp) | 通过[aclnnGridSampler3D](../grid_sample/docs/aclnnGridSampler3D.md)方式调用GridSampler3D算子。 |
| GE图模式 | [test_geir_grid_sampler3_d](examples/test_geir_grid_sampler3_d.cpp) | 通过[算子IR](op_graph/grid_sampler3_d_proto.h)构图方式调用GridSampler3D算子。 |
