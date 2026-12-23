# YoloV3DetectionOutputV2

[English](./README_en.md) | 简体中文

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960PR&960DT系列产品</term> | × |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

- 本算子由CANNBot DSL（Domain-Specific Language，领域特定语言）实现。

## 功能说明

- 算子功能：YOLO V3检测后处理。对外输入只有动态张量列表`x`（`N = 3S + 1`）；`windex`/`hindex`不作为用户输入暴露，由算子内部按特征图网格行主序生成（等价于融合pass按`H_i`、`W_i`生成`windex_i[p] = p % W_i`、`hindex_i[p] = p // W_i`常量索引）。算子完成坐标解码、目标置信度过滤、类别分数过滤、逐类别稳定TopK与贪心NMS，并按属性分平面紧密输出检测框及每图有效框数。

- 计算公式：

  `x`的顺序固定为：

  ```text
  x = [coord_0..coord_{S-1}, obj_0..obj_{S-1}, class_0..class_{S-1}, img_info]
  ```

  对每个batch样本独立执行。设`S`为检测头（尺度）数量，`N = 3S + 1`，第`i`个尺度的特征图宽高为`W_i`、`H_i`，网格点数`hw_i = H_i * W_i`。对anchor `a`、展平网格位置`p ∈ [0, hw_i)`（`c = p % W_i`，`r = p // W_i`）：

  $$
  c_x = \frac{(p_x + c) / W_i \cdot netW - padX}{newW}, \quad
  c_y = \frac{(p_y + r) / H_i \cdot netH - padY}{newH}
  $$

  $$
  b_w = \frac{\exp(t_w) \cdot a_w}{newW}, \quad
  b_h = \frac{\exp(t_h) \cdot a_h}{newH}
  $$

  其中`coord_i`的平面顺序为`x, y, h, w`，`a_w`/`a_h`来自`biases`；当`resize_origin_img_to_net=false`（letterbox）时，`scale = min(netW/imgW, netH/imgH)`、`newW = imgW * scale`、`newH = imgH * scale`、`padX = (netW - newW) / 2`、`padY = (netH - newH) / 2`；当`true`时，`newW = netW`、`newH = netH`、`padX = padY = 0`。

  像素坐标与裁剪：

  $$
  x_1 = \max(0, (c_x - b_w / 2) \cdot imgW), \quad
  y_1 = \max(0, (c_y - b_h / 2) \cdot imgH)
  $$

  $$
  x_2 = \min(imgW - 1, (c_x + b_w / 2) \cdot imgW), \quad
  y_2 = \min(imgH - 1, (c_y + b_h / 2) \cdot imgH)
  $$

  过滤与NMS：

  - `obj <= obj_threshold`时将该候选目标置信度置0；
  - `score = obj * class_i[b, k, a * hw_i + p]`，仅`score > score_threshold`（严格大于）进入该类别NMS；
  - 每个类别按`score`降序稳定排序，取前`pre_nms_topn`个候选，按贪心策略抑制`IoU > iou_threshold`的候选（`intersection > (areaA + areaB) * iou_threshold / (1 + iou_threshold)`）；
  - 每个batch累计输出不超过`post_nms_topn`，达到上限后提前结束；
  - 每个batch按`[x1, y1, x2, y2, score, label]`六个属性平面紧密写出，有效框数`n = box_out_num[b, 0]`，每个平面长度为`n`、平面间不留空洞，`box_out_num[b, 0]`记录有效框数。

## 参数说明

<table style="table-layout: fixed; width: 1576px">
<colgroup>
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 600px">
<col style="width: 300px">
<col style="width: 170px">
</colgroup>
<thead>
<tr>
<th>参数名</th>
<th>输入/输出/属性</th>
<th>描述</th>
<th>数据类型</th>
<th>数据格式</th>
</tr>
</thead>
<tbody>
<tr>
<td>x</td>
<td>输入</td>
<td>动态输入列表，长度N = 3S + 1：S个coord_i（[batch, boxes*4, L_i]）、S个obj_i（[batch, L'_i]）、S个class_i（[batch, classes, L'_i]）和1个img_info（[batch, 4]、[batch*4]或[batch, 4, 1, 1]，顺序[netH, netW, imgH, imgW]）。所有元素dtype一致，且同属float16或float32。</td>
<td>FLOAT16、FLOAT</td>
<td>ND</td>
</tr>
<tr>
<td>biases</td>
<td>属性</td>
<td>anchor宽高列表，长度必须为S * 2 * boxes，按尺度、按anchor依次给出(w, h)。必选。</td>
<td>FLOAT列表</td>
<td>-</td>
</tr>
<tr>
<td>boxes</td>
<td>属性</td>
<td>每个网格点的anchor数量，默认值为3。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>coords</td>
<td>属性</td>
<td>坐标参数个数，当前必须为4，对应(x, y, w, h)；输入缓冲坐标平面顺序为x, y, h, w。默认值为4。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>classes</td>
<td>属性</td>
<td>类别数，取值范围[1, 80]，默认值为80。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>relative</td>
<td>属性</td>
<td>坐标是否按相对方式处理，原型要求必须为true，默认值为true。</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>obj_threshold</td>
<td>属性</td>
<td>目标置信度阈值；obj <= obj_threshold的候选置信度被置0，默认值为0.5。</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>score_threshold</td>
<td>属性</td>
<td>类别分数阈值；最终分数obj * class必须严格大于该值才进入NMS，默认值为0.5。</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>iou_threshold</td>
<td>属性</td>
<td>NMS的IoU阈值；两个同类框的IoU大于该值时低分框被抑制，默认值为0.45。</td>
<td>FLOAT</td>
<td>-</td>
</tr>
<tr>
<td>pre_nms_topn</td>
<td>属性</td>
<td>每个类别在NMS前最多保留的候选框数量，必须大于0，默认值为512。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>post_nms_topn</td>
<td>属性</td>
<td>每个batch最多输出的检测框数量，同时也是输出容量，取值范围[1, 1024]，默认值为512。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>N</td>
<td>属性</td>
<td>x的输入张量总数，必须满足N = 3S + 1，默认值为10。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>resize_origin_img_to_net</td>
<td>属性</td>
<td>图像缩放方式：false表示保持宽高比的letterbox缩放；true表示直接缩放到网络输入尺寸。默认值为false。</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>out_box_dim</td>
<td>属性</td>
<td>box_out维度：3表示[batch, 6, post_nms_topn]；2表示[batch, 6 * post_nms_topn]，两种排布相同。默认值为3。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>box_out</td>
<td>输出</td>
<td>检测框结果，6个属性平面依次为x1、y1、x2、y2、score、label；每个batch仅前n = box_out_num[b, 0]个有效，按属性分平面紧密排列（平面长度n，总有效长度6*n）。</td>
<td>同x</td>
<td>ND</td>
</tr>
<tr>
<td>box_out_num</td>
<td>输出</td>
<td>每个batch的有效检测框数量，shape为[batch, 8]；仅box_out_num[b, 0]有效。</td>
<td>INT32</td>
<td>ND</td>
</tr>
</tbody>
</table>

## 约束说明

- `windex`/`hindex`不作为接口传入；`x`的元素必须为torch.Tensor，所有输入必须在同一设备且dtype一致，仅支持FLOAT16、FLOAT。
- `N`必须满足`N = 3S + 1`且不小于4；`len(x) == N`；`biases`长度必须等于`S * 2 * boxes`；`coord_i`第二维必须等于`boxes * 4`；各尺度输入共享同一`batch`维。
- `coords`必须为4；`classes`取值范围[1, 80]；`relative`必须为True；`pre_nms_topn`必须大于0；`post_nms_topn`取值范围[1, 1024]；`out_box_dim`取值2或3。
- `coord_i`/`obj_i`/`class_i`的最后一维允许包含对齐填充，仅前`H_i * W_i`或`boxes * H_i * W_i`个逻辑元素参与计算；`img_info`顺序为`[netH, netW, imgH, imgW]`。
- 每个尺度特征图尺寸`H_i`、`W_i`的确定方式：若`coord_i`或`obj_i`保留了`H_i`、`W_i`维度（如四维输入）则直接取用；若输入按文档为展平形状且`H_i == W_i`，由`H_i * W_i`自动推导；当展平形状且`H_i != W_i`时，可通过可选关键字`feat_hw=[(H_i, W_i), ...]`显式指定。
- `box_out`按有效框数`n`紧密写入六个属性平面，不可按`post_nms_topn`作为平面步长解析；`out_box_dim=2`仅将`[batch, 6, post_nms_topn]`展平为`[batch, 6 * post_nms_topn]`。
- 实现要求每个尺度的`H_i * W_i * sizeof(dtype) >= 32 Byte`，且融合/索引阶段要求`H_i`、`W_i`静态已知。

## 调用说明

本算子为CANNBot DSL的AOT（Ahead-of-Time，提前编译）Native导出算子，不提供aclnn接口与GE图模式调用，通过DSL发布入口在Python侧调用：

```python
import torch
import torch_npu  # noqa: F401
from yolo_v3_detection_output_v2 import yolo_v3_detection_output_v2

B, boxes, classes = 1, 3, 1
H, W = 4, 4
hw = H * W
coord = torch.randn(B, boxes * 4, hw, dtype=torch.float16, device="npu:0")
obj = torch.randn(B, boxes * hw, dtype=torch.float16, device="npu:0")
cls = torch.randn(B, classes, boxes * hw, dtype=torch.float16, device="npu:0")
img_info = torch.tensor([[416.0, 416.0, 416.0, 416.0]], dtype=torch.float16, device="npu:0")
biases = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
box_out, box_out_num = yolo_v3_detection_output_v2(
    [coord, obj, cls, img_info], biases,
    boxes=boxes, classes=classes, N=4,
)
```

Python入口按环境变量`CANNBOTDSL_NATIVE_BINARY_MODE`（默认`prefer`）解析已发布的AOT产物：安装自定义包后优先加载包内的Native Host归档与设备kernel，未找到时回退为运行期JIT（Just-In-Time，即时编译）编译；设为`require`时只允许使用AOT产物，找不到即报错。未安装时，可将`ASCEND_CUSTOM_OPP_PATH`指向run包解包后的`packages/vendors/<vendor_name>_cv`目录。

## 实现说明

- 基于CANNBot DSL（`cannbotdsl`/`opkit`）实现，源码只有`op_dsl/yolo_v3_detection_output_v2.py`，没有`op_host`/`op_kernel`/`op_api`的C++源码。
- `@export("yolo_v3_detection_output_v2")`以Native方式导出AOT产物：2种数据类型 × S∈{1, 3} × classes∈{1, 80} × 2种缩放模式共16个配置，设备kernel（`.o`与`.json`）位于`kernel/ascend950/yolo_v3_detection_output_v2/`，由`binary_info_config.json`索引，并生成Native Host归档。
- 出包命令：`bash build.sh --pkg --soc=ascend950 --ops=yolo_v3_detection_output_v2`。

## 参考资源

- [English README](README_en.md)
- [算子源码](op_dsl/yolo_v3_detection_output_v2.py)
