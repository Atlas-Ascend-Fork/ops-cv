# PSAMaskGrad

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

算子功能：PSAMaskGrad 是 PSAMask 算子的反向算子，用于计算 Point-wise Spatial Attention(PSA) 注意力图生成过程对输入 x 的梯度。输入为上游传入的梯度 y_grad（形状对应 PSAMask 的输出），按 mask 窗口执行 collect（收集，`psa_type` 为 0）或 distribute（分发，`psa_type` 非 0）的反向重排，输出对输入 x 的梯度 x_grad。该算子运行在 AI CPU 上。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
  <col style="width: 100px">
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
      <td>y_grad</td>
      <td>输入</td>
      <td>形状为[N, h_feature\*w_feature, h_feature, w_feature]的四维张量，表示上游传入的梯度。</td>
      <td>FLOAT16、FLOAT、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x_grad</td>
      <td>输出</td>
      <td>形状为[N, h_mask\*w_mask, h_feature, w_feature]的四维张量，表示计算得到的对输入 x 的梯度，数据类型与 y_grad 一致。</td>
      <td>同 y_grad</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>psa_type</td>
      <td>属性</td>
      <td>必选属性，反向重排方式：取 0 时执行 collect（收集）的反向，取其他值时执行 distribute（分发）的反向。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num</td>
      <td>属性</td>
      <td>必选属性，输入 y_grad 的 batch size，需大于 0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>h_feature</td>
      <td>属性</td>
      <td>必选属性，输入特征图的高度，需大于 0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>w_feature</td>
      <td>属性</td>
      <td>必选属性，输入特征图的宽度，需大于 0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>h_mask</td>
      <td>属性</td>
      <td>必选属性，过完备图的高度，需大于 0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>w_mask</td>
      <td>属性</td>
      <td>必选属性，过完备图的宽度，需大于 0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>half_h_mask</td>
      <td>属性</td>
      <td>必选属性，过完备图高度方向的偏移量（一般为 h_mask 的一半）。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>half_w_mask</td>
      <td>属性</td>
      <td>必选属性，过完备图宽度方向的偏移量（一般为 w_mask 的一半）。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入 y_grad 必须为四维张量，且第二、三、四维需分别为 h_feature\*w_feature、h_feature、w_feature；输出 x_grad 的第一、二、三、四维需分别为 num、h_mask\*w_mask、h_feature、w_feature。
- 属性 h_feature、w_feature 必须大于 0，等于或小于 0 时返回参数校验失败。
- kernel 不校验 h_mask、w_mask 的取值，传入不大于 0 的值时不会报错，输出不保证正确。
- 属性 num 小于 0 时不会报错，输出不保证正确；等于 0 时返回参数校验失败。
- y_grad 与 x_grad 的数据类型必须一致，当前 kernel 支持 FLOAT16、FLOAT、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64；其余数据类型（如 COMPLEX 系列）会返回参数校验失败。
- 未被 mask 窗口覆盖的 x_grad 位置不会被写入，调用方需保证输出内存已初始化为 0。
- 第一维（N）支持动态shape。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_psa_mask_grad](./examples/test_geir_psa_mask_grad.cpp)   | 通过[算子IR](./op_graph/psa_mask_grad_proto.h)构图方式调用PSAMaskGrad算子。 |
