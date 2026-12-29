# SyncResizeBilinearV2

[English](./README_en.md) | 简体中文

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>     |     ×    |

## 功能说明

- 算子功能：使用双线性插值调整图像大小到指定的大小。
- 本算子面向图像切分（sync）场景，计算语义如下：
  - **scale按全局尺寸计算**：ori取`ori_image_size`（缺省为x的实际H、W），out取`size`张量的值（`size`为必选输入）；`align_corners=true`且out>1时scale=(ori-1)/(out-1)，否则scale=ori/out。多设备对同一张图分片处理时，各分片使用相同的全局scale，插值结果全局一致；
  - **高度方向不分片**（outH==sizeH且inH==oriH），本地H即全局H；
  - **宽度方向叠加窗口偏移**（src_start_w / dst_start_w）：y(n,h,w) = bilinear(x, src_w = src_fp - src_start_w)，其中：
    - `half_pixel_centers=true`时src_fp = (w + dst_start_w + 0.5)·scaleW - 0.5（负值截断为0）；
    - 否则src_fp = (w + dst_start_w)·scaleW；
  - src_start_w与dst_start_w均为0时行为与ResizeBilinearV2一致；
  - **输出为本地窗口**：y的H、W由`split_size`决定——有效（2元素）时y=[n,c,splitH,splitW]，缺省（{}）时回退`size`的 [sizeH,sizeW]（全宽输出）；`dst_start_w`表示该本地窗口在全局输出中的W起点，需满足splitH==sizeH且dst_start_w+splitW≤sizeW。

- 计算公式：

  假设x中已知四个点$Q_{11}(x_1, y_1), Q_{12}(x_1, y_2), Q_{21}(x_2, y_1), Q_{22}(x_2, y_2)$的值，下面对数据进行插值，得到y中的一个点坐标$P(a, b)$中的值。

  $$
  f(R_1) = \frac{x_2 - a}{x_2 - x_1}f(Q_{11}) + \frac{a - x_1}{x_2 - x_1}f(Q_{21})
  $$

  $$
  f(R_2) = \frac{x_2 - a}{x_2 - x_1}f(Q_{12}) + \frac{a - x_1}{x_2 - x_1}f(Q_{22})
  $$

  $$
  f(P) = \frac{y_2 - b}{y_2 - y_1}f(R_{1}) + \frac{b - y_1}{y_2 - y_1}f(R_{2})
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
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
      <td>输入图像的四维Tensor，对应公式中x。数据格式支持NCHW、NHWC。</td>
      <td>FLOAT32</td>
      <td>NCHW、NHWC</td>
    </tr>
    <tr>
      <td>size</td>
      <td>输入</td>
      <td>输出图像的高和宽。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>ori_image_size</td>
      <td>可选属性</td>
      <td>分片输入场景下全局图像的(H, W)尺寸，用于按全局尺寸计算缩放比例；默认值为{}，表示取x的实际H、W。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>split_size</td>
      <td>可选属性</td>
      <td>本地输出窗口的(H, W)尺寸 [splitH, splitW]；默认值为{}，表示输出全宽。详见功能说明中的“输出为本地窗口”。</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>src_start_w</td>
      <td>可选属性</td>
      <td>分片输入的局部窗口在源全局图像中的W方向起始偏移；默认值为0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dst_start_w</td>
      <td>可选属性</td>
      <td>输出局部窗口在输出全局图像中的W方向起始偏移；默认值为0。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>align_corners</td>
      <td>可选属性</td>
      <td>为true时对齐输入和输出图像四角像素的中心；默认为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>half_pixel_centers</td>
      <td>可选属性</td>
      <td>为true时按半像素中心坐标进行采样；不能与align_corners同时为true，默认为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>双线性插值调整后图像，对应公式中y。数据类型与x一致，数据格式与x一致。</td>
      <td>FLOAT32</td>
      <td>NCHW、NHWC</td>
    </tr>
  </tbody></table>

## 约束说明

- `align_corners`和`half_pixel_centers`不能同时为true。
- 输出y的数据类型与输入x的数据类型一致。
- x与y的数据格式须一致，支持NCHW、NHWC。
- src_start_w与dst_start_w须为非负；传入ori_image_size时需满足oriH==inH且src_start_w+inW≤oriW；size张量的值需满足sizeH==outH且dst_start_w+outW≤sizeW（outH/outW为本地输出高宽，详见功能说明中的“输出为本地窗口”），否则算子返回失败。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式（GE图） | [test_geir_sync_resize_bilinear_v2.cpp](examples/test_geir_sync_resize_bilinear_v2.cpp) | 通过[算子IR](op_graph/sync_resize_bilinear_v2_proto.h)构图方式调用SyncResizeBilinearV2算子。 |
