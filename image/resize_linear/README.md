# ResizeLinear

## 产品支持情况

| 产品 | 是否支持 |
| :---- | :----: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |

## 功能说明

- 算子功能：使用单线性插值调整图像大小到指定的大小。
- 计算公式：

  对一维数据使用周围两个点进行加权插值
  $$
  y = \frac{x_1 - x}{x_1 - x_0}y_0 + \frac{x - x_0}{x_1 - x_0}y_1
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 300px">
    <col style="width: 250px">
    <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>输入图像的三维Tensor，形状为(N, C, L)，对应公式中x。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>size</td>
      <td>输入</td>
      <td>长度为1的一维INT32 Tensor，给出输出L维的大小。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>单线性插值调整后图像，对应公式中y。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>可选属性</td>
      <td><ul><li>bool类型，决定插值坐标的映射方式：取true时输入和输出张量按角像素中心点对齐，插值坐标按$L \times \frac{L_{src}-1}{L_{dst}-1}$映射；取false时采用half pixel方式，插值坐标按$(L+0.5) \times scaleL - 0.5$映射。</li><li>当输出L与输入L相同时，输出为输入的纯拷贝，该属性不参与计算。</li><li>默认值为false。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>可选属性</td>
      <td><ul><li>输出L维的空间尺寸乘数，取值必须为有限值。align_corners=false且scale大于0时，有效缩放系数scaleL取1/scale参与坐标映射；scale小于或等于0（含缺省）时，scaleL按$L_{src}/L_{dst}$计算。</li><li>当输出L与输入L相同时，输出为输入的纯拷贝，该属性不参与计算。</li><li>默认值为0.0。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- x必须为3维Tensor（NCL排布，形状为(N, C, L)），x与y的N、C维必须一致，且各维大小必须大于0。
- size必须为INT32类型的一维Tensor，元素个数必须为1，其取值必须大于0且等于输出y的L维大小。
- 属性scale必须为有限值，取值为+inf、-inf或NaN时算子校验失败并拒绝执行；scale的其余取值域（如非正值时的哨兵语义）未进一步定义。
- 当输出L与输入L相同时，算子执行纯拷贝，align_corners与scale属性不参与计算。
- x、size、y上使用动态shape标记（-1、-2）的语义当前未定义，公开资料未声明其支持边界。
- 违反上述约束时算子报错拒绝：GE图模式（算子IR）路径在Shape推导或Tiling校验阶段失败并返回错误；aclnn API（aclnnUpsampleLinear1d）路径的参数校验约束与错误码约定（如ACLNN_ERR_PARAM_INVALID，161002）参见[接口文档](../upsample_linear1d/docs/aclnnUpsampleLinear1d.md)。

## 调用说明

| 调用方式 | 样例代码 | 说明                                                                                                 |
| ---- | ---- |----------------------------------------------------------------------------------------------------|
| aclnn API  | [test_aclnn_resize_linear](examples/test_aclnn_resize_linear.cpp) | 通过[aclnnUpsampleLinear1d](../upsample_linear1d/docs/aclnnUpsampleLinear1d.md)接口方式调用ResizeLinear算子。 |
| GE图模式 | -  | 通过[算子IR](op_graph/resize_linear_proto.h)构图方式调用ResizeLinear算子。         |
