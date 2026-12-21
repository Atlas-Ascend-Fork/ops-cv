# SyncResizeBilinearV2Grad

[English](./README_en.md) | 简体中文

## 产品支持情况

| 产品 | 是否支持 |
| :---- | :----: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

计算双线性插值缩放算子`SyncResizeBilinearV2`的反向梯度：将上游梯度`grads`按正向插值权重累加回原图尺寸，得到`y`。

`src_start_w`和`dst_start_w`用于恢复按宽度切分后的采样坐标；`original_image`仅提供输出的形状和数据类型，不读取其数据。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :---- | :---- | :---- | :---- | :---- |
| grads | 输入 | 正向缩放输出的梯度，四维张量。 | FLOAT32 | NCHW、NHWC |
| original_image | 输入 | 正向缩放的原图张量，N、C维与grads一致。 | FLOAT32 | NCHW、NHWC |
| y | 输出 | 原图梯度，形状、数据类型和格式与original_image一致。 | FLOAT32 | NCHW、NHWC |
| size | 可选属性 | grads的空间尺寸`[H1, W1]`；默认`[]`，表示使用实际输入形状。 | LIST_INT | - |
| ori_image_size | 可选属性 | original_image的空间尺寸`[H0, W0]`；默认`[]`，表示使用实际输入形状。 | LIST_INT | - |
| src_start_w | 可选属性 | 原图的宽度裁剪偏移，默认`0`。 | INT | - |
| dst_start_w | 可选属性 | 缩放后图像的宽度裁剪偏移，默认`0`。 | INT | - |
| align_corners | 可选属性 | 为`true`时对齐输入和输出图像四角像素的中心，默认`false`。 | BOOL | - |
| half_pixel_centers | 可选属性 | 为`true`时按半像素中心坐标采样，默认`false`。 | BOOL | - |

## 约束说明

- 仅支持FLOAT32；grads、original_image和y的数据格式必须一致。
- 执行时输入、输出必须为确定的四维形状，各维长度大于0，不支持空Tensor。
- `size`和`ori_image_size`非空时必须包含两个元素，且与对应输入的实际H、W维一致。
- `align_corners`和`half_pixel_centers`不能同时为`true`。
- 裁剪偏移与空间尺寸组合必须保证坐标运算可用int64表示，超出范围时返回错误。
- 使用FP32累加，精度容差为`1e-5`（stat_rel_err判据）。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| GE图模式 | [test_geir_sync_resize_bilinear_v2_grad](examples/arch35/test_geir_sync_resize_bilinear_v2_grad.cpp) | 通过[算子IR](op_graph/sync_resize_bilinear_v2_grad_proto.h)构图调用。 |
