# RotatedNMS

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

算子功能：RotatedNMS 算子对旋转框按得分从高到低执行非极大值抑制，逐次移除与已保留框中任意一个交并比（IoU）大于 `iou_threshold` 的低分框，输出保留下来的旋转框及其索引。该算子运行在 AI CPU 上。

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
      <td>boxes</td>
      <td>输入</td>
      <td>形状为[N, 5]的二维张量，每行是一个旋转框，按(x, y, w, h, angle)组织，angle 为旋转角度。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scores</td>
      <td>输入</td>
      <td>形状为[N]的一维张量，表示每个旋转框的得分。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>labels</td>
      <td>输入</td>
      <td>形状为[N]的一维张量，表示每个旋转框的类别标签，当前实现不参与计算。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>selected_detections</td>
      <td>输出</td>
      <td>形状为[M, 5]的二维张量，按得分降序存放保留的旋转框，M 为保留框的个数。</td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>keep_indices</td>
      <td>输出</td>
      <td>形状为[M]的一维张量，表示保留框在输入 boxes 中的下标。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>iou_threshold</td>
      <td>属性</td>
      <td>必选属性，交并比阈值，IoU 大于该阈值的低分框会被抑制。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>is_angle</td>
      <td>属性</td>
      <td>可选属性，表示 boxes 中的角度单位是否为角度制，默认true；取false时角度按弧度制解析。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- boxes 必须为二维张量且第二维为 5，scores 必须为一维张量，且 scores 的元素个数必须与 boxes 的第一维一致。
- 当前 kernel 实现按 boxes、scores 为 FLOAT，keep_indices 为 INT32 编写，不校验数据类型；传入其他数据类型时不会报错，但计算结果不保证正确。
- 得分相同时按 boxes 中的下标顺序保留，排序使用稳定排序。
- 输出 selected_detections、keep_indices 的缓冲区由调用方按[N, 5]、[N]申请，算子只写入实际保留的框数据并回写实际个数。
- 第一维（N）支持动态shape。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用 | [test_geir_rotated_nms](./examples/test_geir_rotated_nms.cpp)   | 通过[算子IR](../../common/inc/op_graph/op_cv_proto_extend.h)构图方式调用RotatedNMS算子。 |
