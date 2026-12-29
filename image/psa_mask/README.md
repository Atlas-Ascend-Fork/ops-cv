# PSAMask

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

算子功能：PSAMask 算子实现 Point-wise Spatial Attention(PSA) 的注意力图生成。输入为上游计算得到的全局注意力图，算子按 mask 窗口在每个特征点位置上执行 collect（收集，`psa_type` 为 0）或 distribute（分发，`psa_type` 非 0）重排，输出像素级的全局注意力图。该算子运行在 AI CPU 上。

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
      <td>x</td>
      <td>输入</td>
      <td>形状为[N, h_mask\*w_mask, h_feature, w_feature]的四维张量，表示上游计算得到的全局注意力图。</td>
      <td>FLOAT16、FLOAT、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>形状为[N, h_feature\*w_feature, h_feature, w_feature]的四维张量，表示生成的像素级全局注意力图，数据类型与 x 一致。</td>
      <td>同 x</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>psa_type</td>
      <td>属性</td>
      <td>必选属性，注意力图生成方式：取 0 时执行 collect（收集），取其他值时执行 distribute（分发）。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num</td>
      <td>属性</td>
      <td>必选属性，输入 x 的 batch size，需大于 0。</td>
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

- 输入 x 必须为四维张量，且第一维需与属性 num 一致，第二、三、四维需分别为 h_mask\*w_mask、h_feature、w_feature；输出 y 的第一、二、三、四维需分别为 num、h_feature\*w_feature、h_feature、w_feature。
- 属性 h_feature、w_feature 必须大于 0，等于或小于 0 时返回参数校验失败。
- kernel 不校验 h_mask、w_mask 的取值，传入不大于 0 的值时不会报错，输出不保证正确。
- 属性 num 小于 0 时不会报错，输出不保证正确；等于 0 时返回参数校验失败。
- x 与 y 的数据类型必须一致，当前 kernel 支持 FLOAT16、FLOAT、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64；其余数据类型（如 COMPLEX 系列）会返回参数校验失败。
- 第一维（N）支持动态shape。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_psa_mask](./examples/test_geir_psa_mask.cpp)   | 通过[算子IR](./op_graph/psa_mask_proto.h)构图方式调用PSAMask算子。 |
