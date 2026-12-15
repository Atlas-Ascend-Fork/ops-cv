# Resize

简体中文 | [English](./README_en.md)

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

- 算子功能：对四维输入张量按nearest、linear或cubic插值方式缩放H、W两个空间维度，输出指定大小的张量。本目录提供该算子的AI CPU实现；算子原型注册于CANN内置IR，图优化融合规则见[op_graph/fusion_pass](./op_graph/fusion_pass)。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|-----|----------|------|------|------|
| x   | 输入       | 四维Tensor，shape为(batch, channel, height, width)。 | INT8、UINT8、INT16、UINT16、INT32、INT64、FLOAT16、FLOAT、DOUBLE | NCHW |
| roi | 可选输入   | 一维FLOAT Tensor，仅coordinate_transformation_mode为"tf_crop_and_resize"时生效，本实现不支持该模式。 | FLOAT16、FLOAT、DOUBLE | ND |
| scales | 可选输入 | 一维FLOAT Tensor，各维度缩放系数；本实现未使用，缩放比例由sizes决定。 | FLOAT | ND |
| sizes | 可选输入 | 输出张量各维度大小，长度为4，其中第2、3个元素分别表示输出高度和宽度。 | INT32、INT64 | ND |
| coordinate_transformation_mode | 可选属性 | 坐标变换方式，支持"pytorch_half_pixel"、"align_corners"。默认值为"half_pixel"。 | STRING | - |
| cubic_coeff_a | 可选属性 | cubic插值系数，仅mode为"cubic"时生效，支持-0.75、-0.5。默认值为-0.75。 | FLOAT | - |
| exclude_outside | 可选属性 | 是否排除张量外采样点。默认值为0。本实现未使用。 | INT | - |
| extrapolation_value | 可选属性 | 外推值。默认值为0.0。本实现未使用。 | FLOAT | - |
| mode | 可选属性 | 插值方式："nearest"、"linear"、"cubic"。默认值为"nearest"。 | STRING | - |
| nearest_mode | 可选属性 | nearest插值取整方式："round_prefer_floor"、"round_prefer_ceil"、"floor"、"ceil"。默认值为"round_prefer_floor"。 | STRING | - |
| y   | 输出       | 四维Tensor，shape由sizes决定，数据类型与输入x相同。 | INT8、UINT8、INT16、UINT16、INT32、INT64、FLOAT16、FLOAT、DOUBLE | NCHW |

## 约束说明

- 输入x必须为四维NCHW Tensor，且height、width大于0。
- sizes必须为长度4的一维Tensor，输出高度、宽度取值范围为(0, 100000)。
- linear、cubic模式不支持整型输入（INT8、INT16、INT32、INT64、UINT8）。
- coordinate_transformation_mode仅支持"pytorch_half_pixel"与"align_corners"。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|--------|------|
| Kernel单元测试 | [test_resize](./tests/ut/op_kernel_aicpu/test_resize.cpp) | AI CPU kernel功能验证用例。 |
