# YoloBoxesEncode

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

将锚框`anchor_boxes`与真实框`gt_bboxes`编码为YOLO回归delta `encoded_bboxes`。对每个框计算FLOAT32中心`(x0+x1)/2`、`(y0+y1)/2`和宽高`x1-x0`、`y1-y0`。

中心输出为`clip((gt_center-anchor_center)/stride + 0.5, 1e-6, 1-1e-6)`，尺寸输出为`ln(clamp(gt_size/anchor_size, 1e-6, 65504))`。`stride`在两种模式下都按INT32→FLOAT32→FLOAT16→FLOAT32转换；`high_performance`还会将FLOAT32框输入和输出经过FLOAT16往返。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :---- | :---- | :---- | :---- | :---- |
| anchor_boxes | 输入 | 锚框，`[N,4]`，连续ND | FLOAT16、FLOAT32 | ND |
| gt_bboxes | 输入 | 真实框，`[N,4]`，dtype与anchor_boxes一致 | FLOAT16、FLOAT32 | ND |
| stride | 输入 | 每个框对应的步长，`[N]` | INT32 | ND |
| encoded_bboxes | 输出 | 编码结果，`[N,4]`，dtype与输入框一致 | FLOAT16、FLOAT32 | ND |
| performance_mode | 可选属性 | `high_precision`或`high_performance`，默认`high_precision` | STRING | - |

## 约束说明

- `1 <= N <= 20480`，`anchor_boxes`/`gt_bboxes`的形状必须为`[N,4]`且一致，`stride`的形状必须为`[N]`。
- 三个输入必须连续ND；`anchor_boxes`与`gt_bboxes`的dtype必须一致且为FLOAT16或FLOAT32；`stride`必须为INT32。
- 仅支持`performance_mode`为`high_precision`/`high_performance`；输出dtype与输入框一致。
- 空Tensor、N超范围、dtype不一致、`stride`非INT32等输入会被推理/校验拒绝。
- 算术和非有限值分类遵循有序FLOAT32语义（非有限值处理与既有YoloBoxesEncode实现保持一致）；`high_performance`的FLOAT16往返不可省略。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| GE图模式 | [test_geir_yolo_boxes_encode](examples/test_geir_yolo_boxes_encode.cpp) | 复用已有YoloBoxesEncode [算子IR](../../common/inc/op_graph/op_cv_proto_extend.h) 构图调用。 |
