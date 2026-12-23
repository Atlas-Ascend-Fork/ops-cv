# YUV4442YUV422

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                     |     √    |
| <term>Ascend 950PR&950DT系列产品</term>                     |     √    |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                               |    ×     |

## 功能说明

- 将YUV444格式的图像数据转换为YUV422格式，按YUYV字节顺序打包输出。
- 输入形状为 (h, w, 4)，通道为 [Y, U, V, pad]。输出形状为 (h, w, 2)。按行优先顺序将像素展平后配对，偶数索引输出 [Y, U]，奇数索引输出 [Y, V]，忽略填充通道。

$$
p = i \cdot w + j
$$
$$
y[i,j,0] = \text{clip\_uint8}(x[i,j,0])
$$
$$
y[i,j,1] = \text{clip\_uint8}(x[i,j,1 + (p \bmod 2)])
$$

- 从float16转换为uint8时，先就近取整（半值取偶，如2.5 → 2、3.5 → 4），再将结果限制在[0, 255]内，即clip_uint8(x) = min(max(round(x), 0), 255)。NaN、-Inf及小于0的值输出0，+Inf及大于255的值输出255。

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
      <td>x</td>
      <td>输入</td>
      <td>YUV444 输入图像数据，shape 为 (h, w, 4)，每像素 4 通道 [Y, U, V, pad]；其中第 4 个通道（索引 3）会被忽略。</td>
      <td>FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>YUV422输出图像数据，形状为(h, w, 2)，按YUYV字节顺序打包。展平后，偶数索引输出[Y, U]，奇数索引输出[Y, V]。</td>
      <td>UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入必须为 3 维张量，第三维固定为 4（通道顺序为 [Y, U, V, pad]，第 4 个通道（索引 3）会被忽略）。
- 输出为 3 维张量，前两个维度与输入相同，第三维固定为 2；连续内存按YUYV字节顺序打包。
- 宽度为奇数时，相邻两行的起始色度通道交替。例如，2×3图像的第一行依次取U、V、U，第二行依次取V、U、V。
- 仅支持 float16 输入、uint8 输出。
- 输入输出要求连续存储（ND layout）。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| GE图模式 | [test_geir_yuv4442_yuv422](examples/test_geir_yuv4442_yuv422.cpp)  | 通过[算子IR](op_graph/yuv4442_yuv422_proto.h)构图方式调用YUV4442YUV422算子。         |
