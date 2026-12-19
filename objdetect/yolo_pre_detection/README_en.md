# YoloPreDetection

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :--- | :---: |
| <term>Ascend 960PR&960DT products</term> | × |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

- This operator is implemented with CANNBot DSL (Domain-Specific Language) and is compiled and released only on `ascend950`. Other SoCs are skipped at build time with a `skip` log.

## Function Description

- Operator function: YoloPreDetection is a front-stage operator of YOLO v2/v3/v5 detection post-processing. It applies activation, split and reordering to the detection-head output and produces coordinates, object confidence and class probabilities in one call. The channel dimension of input `x` is organized as `[a, f, ...]`: `a ∈ [0, boxes)` is the anchor index, and `f ∈ [0, coords+1+classes)` holds `coords` coordinate values, one object-confidence value (obj) and `classes` class scores.

- Formulas:

  Let `j = h·W + w` denote a flattened cell, `σ` denote sigmoid, and `F = coords + 1 + classes`:

  $$
  coord\_data[n, g \cdot boxes + a, j] = \sigma(x[n, a \cdot F + perm^{-1}(g), j]), \quad g \in [0, 4)
  $$

  $$
  obj\_prob[n, a \cdot H \cdot W + j] = act\_obj[n, a, j]
  $$

  $$
  classes\_prob[n, k, a \cdot H \cdot W + j] = act\_cls[n, a, k, j]
  $$

  Here `perm = [0, 1, 3, 2]`; the output coordinate field order changes from the input `x, y, w, h` to `x, y, h, w`. `act_*` depends on the activation mode. For MODE_2/MODE_4, softmax performs a max-shift in the FLOAT32 domain, accumulates sequentially, then rounds back to the target data type.

## Parameters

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
<th>Parameter</th>
<th>Input/Output/Attribute</th>
<th>Description</th>
<th>Data Type</th>
<th>Format</th>
</tr>
</thead>
<tbody>
<tr>
<td>x</td>
<td>Input</td>
<td>Detection-head output with shape (N, C, H, W), where C = boxes * (coords + 1 + classes).</td>
<td>FLOAT16, BFLOAT16, FLOAT</td>
<td>NCHW</td>
</tr>
<tr>
<td>boxes</td>
<td>Attribute</td>
<td>Number of anchors. The value must be greater than or equal to 1. Default value: 3.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>coords</td>
<td>Attribute</td>
<td>Number of coordinates. The value is always 4.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>classes</td>
<td>Attribute</td>
<td>Number of classes. The value ranges from 1 to 1024. Default value: 80.</td>
<td>INT</td>
<td>-</td>
</tr>
<tr>
<td>yolo_version</td>
<td>Attribute</td>
<td>YOLO version. The value can be "V2", "V3" or "V5". Default value: "V5".</td>
<td>STRING</td>
<td>-</td>
</tr>
<tr>
<td>softmax</td>
<td>Attribute</td>
<td>Whether to apply softmax over classes. It takes effect only when yolo_version is "V2". Default value: False.</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>background</td>
<td>Attribute</td>
<td>Whether to keep the background class. It takes effect only when yolo_version is "V2". Default value: False.</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>softmaxtree</td>
<td>Attribute</td>
<td>Reserved parameter. The value is always False.</td>
<td>BOOL</td>
<td>-</td>
</tr>
<tr>
<td>coord_data</td>
<td>Output</td>
<td>Coordinate output with shape (N, boxes * 4, H * W) and field order x, y, h, w.</td>
<td>Same as x</td>
<td>ND</td>
</tr>
<tr>
<td>obj_prob</td>
<td>Output</td>
<td>Object confidence output with shape (N, boxes * H * W).</td>
<td>Same as x</td>
<td>ND</td>
</tr>
<tr>
<td>classes_prob</td>
<td>Output</td>
<td>Class probability output with shape (N, classes, boxes * H * W).</td>
<td>Same as x</td>
<td>ND</td>
</tr>
</tbody>
</table>

- The activation mode is determined by `yolo_version`, `softmax` and `background`:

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
<th>Mode</th>
<th>Activation</th>
</tr>
</thead>
<tbody>
<tr>
<td>V3/V5</td>
<td>-</td>
<td>-</td>
<td>MODE_1</td>
<td>All sigmoid (softmax and background ignored)</td>
</tr>
<tr>
<td>V2</td>
<td>false</td>
<td>false</td>
<td>MODE_1</td>
<td>All sigmoid</td>
</tr>
<tr>
<td>V2</td>
<td>true</td>
<td>false</td>
<td>MODE_2</td>
<td>Coordinate and obj sigmoid independently; in-group softmax over classes</td>
</tr>
<tr>
<td>V2</td>
<td>false</td>
<td>true</td>
<td>MODE_3</td>
<td>Coordinate and class sigmoid; obj pass-through (bit-identical to input)</td>
</tr>
<tr>
<td>V2</td>
<td>true</td>
<td>true</td>
<td>MODE_4</td>
<td>Coordinate sigmoid; obj and classes concatenated into one group, joint softmax, then split</td>
</tr>
</tbody>
</table>

## Constraints

- `x` must be a rank-4 NCHW tensor with positive dimensions and must reside on an NPU device. The supported data types are FLOAT16, BFLOAT16 and FLOAT.
- `ValueError(shape_mismatch)` is raised when `x` is not rank-4 or has non-positive dimensions, when `x` is not on an NPU device (error code `device not supported`), or when `C` does not equal `boxes * (coords + 1 + classes)`.
- `coords` must be 4, `boxes` must be greater than or equal to 1, `classes` must range from 1 to 1024, `yolo_version` must be valid and `softmaxtree` must be False; otherwise `ValueError(attribute_value_out_of_range)` is raised.
- `TypeError(null_input)` is raised when `x` is not a tensor, and `TypeError(dtype_not_supported)` is raised for an unsupported input data type. Attribute-domain validation precedes the channel check.
- A non-contiguous input `x` is materialized as a contiguous copy before output allocation. The three outputs are allocated exclusively by the host; their data type and device follow `x`, with no aliasing.
- Compilation enumerates 9 variants keyed by (data type, classes bucket): classes in [1, 128] maps to b1, [129, 256] to b2, and [257, 1024] to b3.

## Call Description

This operator is an AOT (Ahead-of-Time) Native export of CANNBot DSL. It provides neither an aclnn API nor GE graph-mode invocation. Call the DSL entry from Python:

```python
import torch
import torch_npu  # noqa: F401
from yolo_pre_detection import yolo_pre_detection

x = torch.randn(1, 255, 19, 19, dtype=torch.float16, device="npu:0")
coord_data, obj_prob, classes_prob = yolo_pre_detection(x, boxes=3, coords=4, classes=80, yolo_version="V5")
```

The Python entry resolves published AOT artifacts according to the environment variable `CANNBOTDSL_NATIVE_BINARY_MODE` (default `prefer`): once the custom package is installed, the Native Host archive and device kernels in the package are preferred, and the entry falls back to runtime JIT (Just-in-Time) compilation when none is found. With `require`, only AOT artifacts are allowed and a missing artifact is an error. Without installation, point `ASCEND_CUSTOM_OPP_PATH` to the `packages/vendors/<vendor_name>_cv` directory of the extracted run package.

## Implementation

- The operator is implemented with CANNBot DSL (`cannbotdsl`/`opkit`). The only source is `op_dsl/yolo_pre_detection.py`; there is no C++ code under `op_host`/`op_kernel`/`op_api`.
- `@export("yolo_pre_detection")` publishes AOT artifacts as Native exports: 3 data types × 3 `classes` buckets give 9 device kernels (`.o` and `.json` under `kernel/ascend950/yolo_pre_detection/`) plus a Native Host archive, and the device kernels are indexed by `binary_info_config.json`.
- The operator is compiled only with `--soc=ascend950`. Package command: `bash build.sh --pkg --soc=ascend950 --ops=yolo_pre_detection`. On other SoCs a `skip` message is printed and the operator is skipped.

## References

- [Chinese README](README.md)
- [Operator source](op_dsl/yolo_pre_detection.py)
