# RotatedIou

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

计算两组二维旋转框之间的交并比（IoU）或交集比（IoF）。输入`boxes=[B,5,N]`、`query_boxes=[B,5,K]`，5个通道为`(cx,cy,w,h,theta_deg)`（`trans=false`）或`(x1,y1,x2,y2,theta_deg)`（`trans=true`）。`is_cross=true`时输出`iou=[B,N,K]`；否则要求`N==K`，输出`[B,N,1]`。

kernel先解码两个框，将query旋转到参考框坐标系，构造交叠多边形并累加各边贡献，最后按IoU或IoF公式计算比值。所有中间计算使用FLOAT32。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :---- | :---- | :---- | :---- | :---- |
| boxes | 输入 | 参考旋转框，`[B,5,N]` | FLOAT32 | ND |
| query_boxes | 输入 | 查询旋转框，`[B,5,K]` | FLOAT32 | ND |
| iou | 输出 | `is_cross=true`为`[B,N,K]`，否则为`[B,N,1]` | FLOAT32 | ND |
| trans | 可选属性 | `false`表示`(cx,cy,w,h,theta)`，`true`表示`(x1,y1,x2,y2,theta)`，默认`false` | BOOL | - |
| mode | 可选属性 | `iou`或`iof`，默认`iou` | STRING | - |
| is_cross | 可选属性 | 是否计算两组框的笛卡尔积；`false`时要求`N==K`，默认`true` | BOOL | - |
| v_threshold | 可选属性 | 面积阈值，当前仅支持`0` | FLOAT | - |
| e_threshold | 可选属性 | 边缘阈值，当前仅支持`0` | FLOAT | - |

## 约束说明

- 输入必须为FLOAT32、rank 3，且第1维为5；`boxes`与`query_boxes`的batch维必须一致。
- `B`取值1~8，`N`不超过65472，`K`不超过2000，且`B*N*K`不超过31426560。
- `is_cross=false`时必须`N==K`，输出第2维为1。
- `v_threshold`、`e_threshold`必须为`0`；空Tensor、rank非3、通道非5等输入会被拒绝。
- 快速数值域：所有有限输入绝对值不超过`2^20`，角度绝对值不超过`16384`度；框尺寸为0（padding，输出0）或处于`[2^-20, 2^20]`。同方向共线贴合边属于未定义输入。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| GE图模式 | [test_geir_rotated_iou](examples/test_geir_rotated_iou.cpp) | 复用已有RotatedIou [算子IR](../../common/inc/op_graph/op_cv_proto_extend.h) 构图调用。 |
