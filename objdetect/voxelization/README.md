# Voxelization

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

算子功能：Voxelization 算子将三维点云按体素尺寸划分到体素网格中，输出每个体素内的点、体素坐标、每个体素的点数以及实际体素个数。该算子运行在 AI CPU 上，与 mmcv 的 Voxelization 算子语义一致。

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
      <td>points</td>
      <td>输入</td>
      <td>形状为[M, C]的二维张量，前3列依次为点的x、y、z坐标，其余列为点的附加特征。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>voxel_size</td>
      <td>输入</td>
      <td>形状为[3]的一维张量，表示x、y、z三个方向的体素尺寸。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>coors_range</td>
      <td>输入</td>
      <td>形状为[6]的一维张量，依次为xmin、ymin、zmin、xmax、ymax、zmax，表示体素网格的坐标范围。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>voxels</td>
      <td>输出</td>
      <td>形状为[M, max_points, C]的三维张量，第i个片段存放第i个体素内的点，未填满的部分保持调用方缓冲区的初始值。</td>
      <td>FLOAT16、FLOAT、DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>coors</td>
      <td>输出</td>
      <td>形状为[M, 3]的二维张量，每行依次为体素的z、y、x坐标。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_points_per_voxel</td>
      <td>输出</td>
      <td>形状为[M]的一维张量，表示每个体素内的点数。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>voxel_num</td>
      <td>输出</td>
      <td>形状为[1]的一维张量，表示实际产生的体素个数。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max_points</td>
      <td>属性</td>
      <td>每个体素最多容纳的点数，默认35；取-1表示不限制。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>max_voxels</td>
      <td>属性</td>
      <td>最多产生的体素个数，默认20000；取-1表示不限制。</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>deterministic</td>
      <td>属性</td>
      <td>是否走确定性分支，默认true，当前仅支持true。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入points必须为二维张量，且三个输入的数据类型必须一致；voxel_size至少包含3个元素，coors_range至少包含6个元素，points的特征数不小于3。
- voxel_size的每个元素必须大于0，coors_range的最大值必须大于对应的最小值，且网格总数不超过2147483647，否则算子返回参数错误。
- 超出coors_range范围的点会被丢弃。
- 体素按点顺序分配编号，达到max_voxels后新体素不再创建；每个体素最多写入max_points个点，max_points为-1时不限制。
- 第一维（M）支持动态shape。
- 输出voxels、coors、num_points_per_voxel的缓冲区由调用方按[M, max_points, C]、[M, 3]、[M]申请，容量需要覆盖max_voxels和max_points允许写入的体素数与点数。
- 算子先把num_points_per_voxel整体清零，再写入实际产生的体素数据；voxels、coors中未被写入的区域保持调用方缓冲区的初始值。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_voxelization](./examples/test_geir_voxelization.cpp)   | 通过[算子IR](./op_graph/voxelization_proto.h)构图方式调用Voxelization算子。 |
