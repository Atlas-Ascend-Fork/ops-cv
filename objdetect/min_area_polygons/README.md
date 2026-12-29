# MinAreaPolygons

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

算子功能：MinAreaPolygons 算子对每个由 9 个二维点构成的点集求面积最小的外接旋转矩形，并输出该矩形的 4 个角点坐标。该算子运行在 AI CPU 上。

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
      <td>pointsets</td>
      <td>输入</td>
      <td>形状为[N, 18]的二维张量，每行表示一个点集，由9个点依次排列而成，每个点的x、y坐标相邻存放。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>polygons</td>
      <td>输出</td>
      <td>形状为[N, 8]的二维张量，每行对应一个点集的最小外接旋转矩形，依次为4个角点的x、y坐标。角点顺序为(xmax, ymin)、(xmin, ymin)、(xmin, ymax)、(xmax, ymax)在矩形局部坐标系下的取值经旋转后所得。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入pointsets必须为二维张量，且第二维固定为18。
- 输出polygons的数据类型与输入pointsets保持一致。
- 输入点集内部点的顺序任意，算子内部会先计算凸包再求最小外接矩形。
- 第一维（N）支持动态shape。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_min_area_polygons](./examples/test_geir_min_area_polygons.cpp)   | 通过[算子IR](./op_graph/min_area_polygons_proto.h)构图方式调用MinAreaPolygons算子。 |
