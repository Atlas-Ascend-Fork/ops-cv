# YoloV5DetectionOutput

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :--- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

- Operator function: YOLOv5 detection output post-processing. Decodes anchor-box predictions from 3 scales (with letterbox inverse mapping and $(2\sigma)^{\alpha}$ scaling), composes object and class scores into detection scores with dual-threshold filtering, then performs stable sorting and per-class greedy non-maximum suppression (NMS), and finally outputs TopK detection boxes and the per-image valid box count under a cross-class cumulative cap.
- Kernel form: PyPTO-Pro DSL (`op_kernel/yolo_v5_detection_output.py`, `@pl.jit` entry), delivered through `enable_pypto_kernel`; host tiling is AscendC C++ (under `op_host/arch35/`).
- Calculation formula:

Anchor decoding (letterbox inverse mapping; $\sigma$ are Sigmoid values already applied on each input channel, $c$/$r$ are cell column/row grid indices, $b_w$/$b_h$ are anchor prior width/height):

$$
x = \frac{(2\sigma_{tx} - 0.5) + c}{w_i} \cdot s_x + b_x, \quad
y = \frac{(2\sigma_{ty} - 0.5) + r}{h_i} \cdot s_y + b_y
$$

$$
w = \frac{(2\sigma_{tw})^{\alpha} \cdot b_w}{net_w} \cdot s_x, \quad
h = \frac{(2\sigma_{th})^{\alpha} \cdot b_h}{net_h} \cdot s_y
$$

Letterbox inverse mapping parameters (aspect-preserving scaling when $resize\_origin\_img\_to\_net=false$; $s_x=s_y=1$, $b_x=b_y=0$ when $true$):

$$
s_x = \frac{net_w}{new_w}, \quad b_x = \frac{1 - s_x}{2}, \quad
s_y = \frac{net_h}{new_h}, \quad b_y = \frac{1 - s_y}{2}
$$

Corner mapping to the original-image pixel domain with single-sided clipping ($x_1$/$y_1$ lower-bounded by 0, $x_2$/$y_2$ upper-bounded by $img-1$):

$$
x_1^p = \max((x - \tfrac{w}{2}) \cdot img_w, \ 0), \quad
x_2^p = \min((x + \tfrac{w}{2}) \cdot img_w, \ img_w - 1)
$$

($y_1^p$/$y_2^p$ likewise, using $h$ and $img_h$.)

Score composition ($\sigma_o$ is the objectness score, $\sigma_c$ the class score):

$$
score = \begin{cases} \sigma_o \cdot \sigma_c, & \sigma_o > obj\_threshold \\ 0, & \text{otherwise} \end{cases}
$$

Before the per-class NMS, an unconditional coordinate swap is applied to each candidate box ($x_1/x_2$ and $y_1/y_2$ each take $\min/\max$, aligned with the TBE `exchange_coordinate` semantics): degenerate boxes produced by single-sided clipping ($x_1^p > x_2^p$) are repaired and then participate in suppression normally, and the output coordinates are the swapped values.

NMS suppression condition (candidate $t$ vs. kept box $q$; suppressed when IoU is strictly greater than the threshold; degenerate zero-area boxes may still occur after the swap ($x_1 = x_2$), and $IoU=0/0=NaN$ is treated as not suppressed):

$$
IoU(t, q) = \frac{Area(t \cap q)}{Area(t) + Area(q) - Area(t \cap q)} > iou\_threshold \Rightarrow \text{suppress}
$$

## Parameters

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Type</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Dynamic input</td>
      <td>Tensor list of N=3K+1 (default N=10, K=3): coord_data×3 (batch, boxes*4, h_i*w_i) + obj_prob×3 (batch, boxes, h_i, w_i) + classes_prob×3 (batch, classes, h_i, w_i) + img_info (batch, 4). Each img_info row is [net_h, net_w, img_h, img_w]. Grid indices windex/hindex are not inputs; they are generated inside the operator.</td>
      <td>FLOAT16 / FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>box_out</td>
      <td>Output</td>
      <td>Detection boxes (batch, 6, post_nms_topn) (flat view (batch, 6*post_nms_topn) when out_box_dim=2). Planes 0..5 are x1p, y1p, x2p, y2p, score, label (label stored as floating class index). Only the first box_out_num[b] positions per batch are valid.</td>
      <td>FLOAT16 / FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>box_out_num</td>
      <td>Output</td>
      <td>Valid box count per image (batch, 8); only [b,0] is valid, the second dim of 8 is 32-byte alignment padding.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>biases</td>
      <td>Required attribute</td>
      <td>Anchor prior (w,h) pairs, length 2*boxes*K; scale i takes segment [2*boxes*i, 2*boxes*(i+1)) with interleaved (bw,bh). Elements must be greater than 0.</td>
      <td>LIST_FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>boxes</td>
      <td>Attribute</td>
      <td>Number of anchors per scale, default 3.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>coords</td>
      <td>Attribute</td>
      <td>Number of coordinates, must be 4, default 4.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>classes</td>
      <td>Attribute</td>
      <td>Number of classes, default 80.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>relative</td>
      <td>Attribute</td>
      <td>Whether to output relative coordinates, default true; when false the decoded results are multiplied by the original image width/height.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>obj_threshold</td>
      <td>Attribute</td>
      <td>Objectness threshold; a candidate is kept only when σo is strictly greater, default 0.5.</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>post_nms_topn</td>
      <td>Attribute</td>
      <td>Maximum output boxes per image after NMS (cross-class cumulative), default 512.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>score_threshold</td>
      <td>Attribute</td>
      <td>Class score threshold; a candidate joins sorting only when its score is strictly greater, default 0.5.</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>iou_threshold</td>
      <td>Attribute</td>
      <td>IoU suppression threshold; suppressed when IoU is strictly greater, default 0.45.</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pre_nms_topn</td>
      <td>Attribute</td>
      <td>Maximum number of candidates per class entering NMS, default 512.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>N</td>
      <td>Attribute</td>
      <td>Total number of dynamic input tensors N=3K+1, default 10.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>resize_origin_img_to_net</td>
      <td>Attribute</td>
      <td>true means the original image is directly resized to the network input size (s=1, b=0); false means letterbox aspect-preserving scaling, default false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out_box_dim</td>
      <td>Attribute</td>
      <td>box_out dim form: 3 for (batch, 6, post_nms_topn), 2 for the flat (batch, 6*post_nms_topn), default 3.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>Attribute</td>
      <td>Anchor width/height scaling exponent (2σ)^α, default 2.0.</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

1. Only <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> (arch35) are supported; all tensors of input x are FLOAT16 or FLOAT32 (uniform dtype; box_out follows the input dtype), ND, with consistent batch within the group, coord channels == boxes*4, and cls channels == classes.
2. Scale count K=3 (dynamic input tensor count N=10); other N values are currently rejected.
3. coords must be 4; boxes ∈ [1, 4] (bias slot domain 2·boxes·K ≤ 24).
4. Per-scale feature map h_i*w_i ∈ [16, 8192].
5. classes ∈ [1, 80].
6. biases length = 2*boxes*K ≤ 24 and all elements > 0.
7. pre_nms_topn and post_nms_topn ∈ [1, 1024].
8. obj_threshold, score_threshold, iou_threshold ∈ [0, 1]; alpha > 0.
9. batch=0 exits early (all-zero output, zero valid count).
9a. Coordinate-swap semantics: before the NMS, candidate boxes have x1/x2 and y1/y2 swapped to (min,max), repairing degenerate boxes that then participate in suppression; outputs carry the swapped coordinates. Kept-box coordinates therefore satisfy x1p ≤ x2p and y1p ≤ y2p, but may exceed the single-sided clipping bounds (e.g. x2p > img_w−1 or x1p < 0 — the lower/upper bound is each guaranteed by the opposite side's clipping).
10. Class short-circuit: a class whose max score is < 0.01 does not enter NMS.
11. Build requirement: pypto_pro must provide `pl.dynamic_input_ptr` and `pl.simt` (`@pl.vector_function(mode="simt", ...)`). The pypto 0.2.1 bundled with CANN 9.3.0 already has SIMT but lacks dynamic-input access, so a newer pypto_pro is required; older toolchains such as CANN 9.2.0-beta.2 lack both. If the requirement is not met, CMake configure skips building this operator (compatibility-monitor builds); it is compiled normally on CANN 9.3.0+ with a pypto_pro that provides these features.

## Invocation Description

| Invocation Method | Sample Code | Description |
| :--- | :--- | :--- |
| GE graph mode | [test_geir_yolo_v5_detection_output](examples/arch35/test_geir_yolo_v5_detection_output.cpp) | Call the YoloV5DetectionOutput operator by constructing a graph in the [operator IR](op_graph/yolo_v5_detection_output_proto.h) mode. |
