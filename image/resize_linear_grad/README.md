# ResizeLinearGrad

## 产品支持情况

| 产品 | 是否支持 |
| :---- | :----: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：[ResizeLinear](../resize_linear/README.md) 的反向传播。
- 计算公式：

  设 $\lambda(x_i)$ 为正向插值输出位置 $x$ 对原始输入位置 $x_i$ 的插值权重，则反向传播按下式将输出梯度累加到输入梯度：

  $$
  \mathrm{gradInput}(x_i) \mathrel{+}= \mathrm{gradOut}(x) \cdot \lambda(x_i)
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
      <td>grads</td>
      <td>输入</td>
      <td>三维Tensor（逻辑形状为[N,C,L_out]），正向ResizeLinear输出的梯度，对应公式中gradOut。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>original_image</td>
      <td>输入</td>
      <td>三维Tensor（逻辑形状为[N,C,L_in]），用于提供正向ResizeLinear输入的形状；N、C维与grads相同。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>三维Tensor（逻辑形状为[N,C,L_in]），对正向ResizeLinear输入的梯度，形状与original_image相同。</td>
      <td>FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>可选属性</td>
      <td><ul><li>bool类型，与正向ResizeLinear的align_corners含义一致，决定插值坐标的映射方式：取true时输入和输出张量按角像素中心点对齐，梯度按$(L_{in}-1)/(L_{out}-1)$的坐标比例散射回传；取false时采用half pixel方式。</li><li>当grads的L维与y的L维相同时，反向执行纯拷贝，该属性不参与计算。</li><li>默认值为false。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>可选属性</td>
      <td><ul><li>正向ResizeLinear的scale属性（输出L维的空间尺寸乘数），反向据此把输出梯度按权重散射回输入位置：align_corners=false且scale大于0时，有效缩放系数scaleL取1/scale参与坐标映射；scale小于或等于0（含缺省）时，scaleL按$L_{in}/L_{out}$计算。</li><li>当grads的L维与y的L维相同时，反向执行纯拷贝，该属性不参与计算。</li><li>默认值为0.0。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>input_size</td>
      <td>属性</td>
      <td>可选，ListInt类型，默认{-1}。表示输出y的shape信息：为默认值{-1}或不为3维时，表示input_size输入非法，需要使用original_image输入，根据original_image推导输出shape并校验其合法性；当取值为3维列表时，表示输出y的shape信息（N、C、L），且需满足N大于等于0、C/L均大于0，否则算子校验失败，此时不对original_image做合法性校验，可传入shape为0的tensor，使用input_size推导输出shape。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- grads必须为三维Tensor（NCL排布，形状为(N, C, L_out)），original_image必须为三维Tensor（形状为(N, C, L_in)），y与original_image形状相同，各维大小必须大于0。
- 当grads的L维与y的L维相同时，反向执行纯拷贝（grads原样回传），align_corners与scale属性不参与计算。
- 属性scale必须为有限值，违反上述约束时算子校验失败并拒绝执行，详细约束说明参见[接口文档](../upsample_bilinear2d_grad/docs/aclnnUpsampleLinear1dBackward.md)。
- input_size为默认值{-1}或不为3维时，表示input_size输入非法，需要使用original_image输入，从original_image推导输出shape并校验original_image合法性；当input_size为3维列表（N、C、L）时表示输出y的shape信息，且需满足N大于等于0、C/L均大于0，否则算子校验失败，此时不对original_image做合法性校验，可传入shape为0的tensor，使用input_size推导输出shape。

## 调用说明

| 调用方式 | 样例代码 | 说明                                                                                                                            |
| ---- | ---- |-------------------------------------------------------------------------------------------------------------------------------|
| aclnn API  | [test_aclnn_resize_linear_grad](examples/test_aclnn_resize_linear_grad.cpp) | 通过[aclnnUpsampleLinear1dBackward](../upsample_bilinear2d_grad/docs/aclnnUpsampleLinear1dBackward.md)接口方式调用ResizeLinearGrad算子。 |
| GE图模式 | -  | 通过[算子IR](op_graph/resize_linear_grad_proto.h)构图方式调用ResizeLinearGrad算子。         |
