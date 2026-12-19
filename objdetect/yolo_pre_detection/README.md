# YoloPreDetection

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

- 本算子由CANNBot DSL（Domain-Specific Language，领域特定语言）实现，仅在`ascend950`上编译发布；其余芯片不参与编译，构建时输出`skip`日志后跳过。

## 功能说明

- 算子功能：YOLO v2/v3/v5检测后处理前置算子，对检测头输出执行激活、拆分与重排，一次性产出坐标、目标置信度与类别概率三路结果。输入`x`的通道维按`[a, f, ...]`组织：`a ∈ [0, boxes)`为anchor序，`f ∈ [0, coords+1+classes)`依次为`coords`个坐标、1个目标置信度（obj）和`classes`个类别分数。

- 计算公式：

  以`j = h·W + w`表示展平后的格子，`σ`为sigmoid，`F = coords + 1 + classes`：

  $$
  coord\_data[n, g \cdot boxes + a, j] = \sigma(x[n, a \cdot F + perm^{-1}(g), j]), \quad g \in [0, 4)
  $$

  $$
  obj\_prob[n, a \cdot H \cdot W + j] = act\_obj[n, a, j]
  $$

  $$
  classes\_prob[n, k, a \cdot H \cdot W + j] = act\_cls[n, a, k, j]
  $$

  其中`perm = [0, 1, 3, 2]`，输出坐标字段序由输入的`x, y, w, h`调整为`x, y, h, w`；`act_*`由激活模式决定，MODE_2/MODE_4的softmax在FLOAT32域做max-shift后按顺序累加，再舍入回目标数据类型。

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
<td>检测头输出，shape为(N, C, H, W)，且C = boxes * (coords + 1 + classes)。</td>
<td>FLOAT16、BFLOAT16、FLOAT</td>
<td>NCHW</td>
</tr>
<tr>
<td>boxes</td>
<td>属性</td>
<td>anchor数，取值≥1，默认值为3。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>coords</td>
<td>属性</td>
<td>坐标数，恒为4。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>classes</td>
<td>属性</td>
<td>类别数，取值范围[1, 1024]，默认值为80。</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>yolo_version</td>
<td>属性</td>
<td>YOLO版本，取值"V2"、"V3"、"V5"，默认值为"V5"。</td>
<td>STRING</td>
<td>-</td>
</tr>
<tr>
<td>softmax</td>
<td>属性</td>
<td>是否对类别做softmax，仅yolo_version为"V2"时生效，默认值为False。</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>background</td>
<td>属性</td>
<td>是否保留背景类，仅yolo_version为"V2"时生效，默认值为False。</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>softmaxtree</td>
<td>属性</td>
<td>保留参数，恒为False。</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>coord_data</td>
<td>输出</td>
<td>坐标输出，shape为(N, boxes * 4, H * W)，字段序为x, y, h, w。</td>
<td>同x</td>
<td>ND</td>
</tr>
<tr>
<td>obj_prob</td>
<td>输出</td>
<td>目标置信度输出，shape为(N, boxes * H * W)。</td>
<td>同x</td>
<td>ND</td>
</tr>
<tr>
<td>classes_prob</td>
<td>输出</td>
<td>类别概率输出，shape为(N, classes, boxes * H * W)。</td>
<td>同x</td>
<td>ND</td>
</tr>
</tbody>
</table>

- 激活模式由`yolo_version`、`softmax`、`background`共同决定：

<table style="table-layout: fixed; width: 1200px">
<colgroup>
<col style="width: 200px">
<col style="width: 150px">
<col style="width: 200px">
<col style="width: 150px">
<col style="width: 500px">
</colgroup>
<thead>
<tr>
<th>yolo_version</th>
<th>softmax</th>
<th>background</th>
<th>模式</th>
<th>激活方式</th>
</tr>
</thead>
<tbody>
<tr>
<td>V3/V5</td>
<td>-</td>
<td>-</td>
<td>MODE_1</td>
<td>全部sigmoid（忽略softmax与background）</td>
</tr>
<tr>
<td>V2</td>
<td>false</td>
<td>false</td>
<td>MODE_1</td>
<td>全部sigmoid</td>
</tr>
<tr>
<td>V2</td>
<td>true</td>
<td>false</td>
<td>MODE_2</td>
<td>坐标与obj独立sigmoid；类别在组内做softmax</td>
</tr>
<tr>
<td>V2</td>
<td>false</td>
<td>true</td>
<td>MODE_3</td>
<td>坐标与类别sigmoid；obj直通（与输入位级一致）</td>
</tr>
<tr>
<td>V2</td>
<td>true</td>
<td>true</td>
<td>MODE_4</td>
<td>坐标sigmoid；obj与类别拼成一组做联合softmax后再拆开分装</td>
</tr>
</tbody>
</table>

## 约束说明

- `x`必须为4维NCHW、各维度为正的张量，且必须位于NPU设备上，数据类型支持FLOAT16、BFLOAT16、FLOAT。
- `x`非4维或维度非正、`x`不在NPU设备上，以及`C`不等于`boxes * (coords + 1 + classes)`时，抛出`ValueError(shape_mismatch)`（设备不匹配时的错误码为`device not supported`）。
- `coords`必须为4，`boxes`取值≥1，`classes`取值范围[1, 1024]，`yolo_version`取值合法且`softmaxtree`为False，否则抛出`ValueError(attribute_value_out_of_range)`。
- `x`不是张量时抛出`TypeError(null_input)`；输入数据类型不支持时抛出`TypeError(dtype_not_supported)`。属性域校验先于通道对账。
- 非连续输入`x`在分配输出前自动物化为连续副本；三路输出由Host侧独占分配，数据类型与device跟随`x`，无别名。
- 编译按(数据类型, classes分桶)枚举9个变体：classes ∈ [1, 128]为b1、[129, 256]为b2、[257, 1024]为b3。

## 调用说明

本算子为CANNBot DSL的AOT（Ahead-of-Time，提前编译）Native导出算子，不提供aclnn接口与GE图模式调用，通过DSL发布入口在Python侧调用：

```python
import torch
import torch_npu  # noqa: F401
from yolo_pre_detection import yolo_pre_detection

x = torch.randn(1, 255, 19, 19, dtype=torch.float16, device="npu:0")
coord_data, obj_prob, classes_prob = yolo_pre_detection(x, boxes=3, coords=4, classes=80, yolo_version="V5")
```

Python入口按环境变量`CANNBOTDSL_NATIVE_BINARY_MODE`（默认`prefer`）解析已发布的AOT产物：安装自定义包后优先加载包内的Native Host归档与设备kernel，未找到时回退为运行期JIT（Just-in-Time，即时编译）编译；设为`require`时只允许使用AOT产物，找不到即报错。未安装时，可将`ASCEND_CUSTOM_OPP_PATH`指向run包解包后的`packages/vendors/<vendor_name>_cv`目录。

## 实现说明

- 基于CANNBot DSL（`cannbotdsl`/`opkit`）实现，源码只有`op_dsl/yolo_pre_detection.py`，没有`op_host`/`op_kernel`/`op_api`的C++源码。
- `@export("yolo_pre_detection")`以Native方式导出AOT产物：3种数据类型 × 3个`classes`分桶共9个设备kernel（`kernel/ascend950/yolo_pre_detection/`下的`.o`与`.json`）和Native Host归档，设备kernel由`binary_info_config.json`索引。
- 仅在`--soc=ascend950`下编译，出包命令：`bash build.sh --pkg --soc=ascend950 --ops=yolo_pre_detection`；其余芯片构建时打印`skip`日志后跳过。

## 参考资源

- [English README](README_en.md)
- [算子源码](op_dsl/yolo_pre_detection.py)
