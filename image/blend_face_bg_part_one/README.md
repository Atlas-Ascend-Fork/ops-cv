# BlendFaceBgPartOne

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

将一张人脸图像按`face_rect`指定的位置累加到背景的三块累加缓冲上，是BlendFaceBg融合流程的第一段。对每个人脸像素`(r, x)`（`0 <= r < h`、`0 <= x < w`）和通道`c`（`c = 0, 1, 2`），记`m = face_mask[r, x, 0]`、`dst_row = r + top`、`dst_col = left + x`：

```text
acc_face[dst_row, dst_col, c] += face_img[r, x, c] * m
acc_mask[dst_row, dst_col, c] += m
max_mask[dst_row, dst_col, c] = max(max_mask[dst_row, dst_col, c], m)
```

三块输出为原地累加缓冲（与同名输入共用存储），矩形以外的像素保持调用前的位模式；`face_img`为uint8时按无符号整数精确加宽到float32后参与乘加。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :---- | :---- | :---- | :---- | :---- |
| face_img | 输入 | 人脸图像，`(h, w, 3)` | FLOAT32、UINT8 | ND |
| face_rect | 输入 | 位置矩形`(4,)`，格式为`[left, top, right, bottom]`；计算只使用`left`、`top` | INT32 | ND |
| face_mask | 输入 | 人脸掩码，`(h, w, 1)`，按通道广播 | FLOAT32 | ND |
| acc_face | 输入/输出 | 人脸累加缓冲，`(h_out, w_out, 3)`，原地更新 | FLOAT32 | ND |
| acc_mask | 输入/输出 | 掩码累加缓冲，`(h_out, w_out, 3)`，原地更新 | FLOAT32 | ND |
| max_mask | 输入/输出 | 最大掩码缓冲，`(h_out, w_out, 3)`，原地更新 | FLOAT32 | ND |

## 约束说明

- 所有张量必须是ND连续布局；`face_img`最后一维为3，`face_mask`最后一维为1，且`face_mask`前两维与`face_img`相同。
- 三块累加缓冲形状一致，均为`(h_out, w_out, 3)`，且输出与同名输入原地共享存储。
- `face_rect`必须满足`0 <= left`、`0 <= top`、`left + w <= w_out`、`top + h <= h_out`；矩形越界属于未定义行为。
- 空Tensor（任一维为0）、rank非3、channel非3、`face_rect`长度非4均会被拒绝。
- 仅支持Ascend 950PR/950DT（DAV_3510）；`face_img`为UINT8时先精确加宽到FLOAT32。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :---- | :---- | :---- |
| ACLNN | [test_aclnn_blend_face_bg_part_one](examples/test_aclnn_blend_face_bg_part_one.cpp) | 通过`aclnnBlendFaceBgPartOne`两段式接口调用，原地更新三块输出缓冲。 |
| GE图模式 | [test_geir_blend_face_bg_part_one](examples/test_geir_blend_face_bg_part_one.cpp) | 通过[算子IR](op_graph/blend_face_bg_part_one_proto.h)构图调用。 |
