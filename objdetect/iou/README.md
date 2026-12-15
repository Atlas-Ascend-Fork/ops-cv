# Iou

[English](./README_en.md) | 简体中文

## 产品支持情况

| 产品 | 是否支持 |
| :---- | :----: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

计算两组矩形框之间的交并比（IoU）或交集比（IoF）。`aligned=false`时计算`bboxes[N,4]`与`gtboxes[M,4]`的笛卡尔积，输出`overlap[M,N]`；`aligned=true`时按位置计算`bboxes[4,N]`与`gtboxes[4,N]`，输出`overlap[N,1]`。

记`Ab=(bx1-bx0+eps)*(by1-by0+eps)`，`Ag`同理；`delta=eps`（aligned）或`eps==1 ? 1 : 0`（cross）。交集`I = max(min(bx1,gx1)-max(bx0,gx0)+delta,0) * max(min(by1,gy1)-max(by0,gy0)+delta,0)`。IoU输出`I/(Ab-I+Ag)`，IoF输出`I/Ag`。中间计算使用FLOAT32，最后按输入dtype舍入。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :---- | :---- | :---- | :---- | :---- |
| bboxes | 输入 | 预测框；`aligned=false`为`[N,4]`，`aligned=true`为`[4,N]` | FLOAT16、FLOAT32 | ND |
| gtboxes | 输入 | 真实框；形状与bboxes对应 | FLOAT16、FLOAT32 | ND |
| overlap | 输出 | `aligned=false`为`[M,N]`，`aligned=true`为`[N,1]` | FLOAT16、FLOAT32 | ND |
| mode | 可选属性 | `iou`或`iof`，默认`iou` | STRING | - |
| eps | 可选属性 | 面积/交集偏移，支持`0`、`0.01`、`1`，默认`1.0` | FLOAT | - |
| aligned | 可选属性 | 是否按位置对齐计算，默认`false` | BOOL | - |

## 约束说明

- bboxes与gtboxes的dtype必须一致，且为FLOAT16或FLOAT32；输出dtype与输入一致。
- `aligned=false`时bboxes/gtboxes的最后一维必须为4，N、M大于0；`aligned=true`时首维必须为4，且两个输入的第二维相同。
- 仅支持`mode`为`iou`/`iof`，`eps`为`0`/`0.01`/`1`。
- 空Tensor、rank非2、dtype不匹配等输入会被推理/校验拒绝。
- 中间计算使用FLOAT32，输出按输入精度舍入。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| GE图模式 | [test_geir_iou](examples/test_geir_iou.cpp) | 通过[算子IR](op_graph/iou_proto.h)构图调用。 |
