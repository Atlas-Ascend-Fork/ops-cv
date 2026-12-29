# GridAssignPositive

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

- Operator function: GridAssignPositive (directory and package name `grid_assign_positive`) is a positive sample assignment operator for object detection training. Based on the masked GT (Ground Truth)-anchor IoU (Intersection over Union) matrix and its row/column maxima and argmax results, it first performs Step 3 threshold assignment and then Step 4 GT fallback write-back, outputting the assignment result for each anchor.

- Calculation formula:

  Let $a$ be `assigned_gt_inds`, $O$ be `overlaps`, $\phi$ be `box_responsible_flags`, $M$ be `max_overlaps`, $A$ be `argmax_overlaps`, $G$ be `gt_max_overlaps`, $P$ be `gt_argmax_overlaps`, $g$ be `num_gts[0]`, $t_p$ be `pos_iou_thr`, $t_m$ be `min_pos_iou`, $\gamma$ be `gt_max_assign_all`, and $D$ be the primary data type (float16 or float32). All comparisons are performed in the numeric domain of type $D$; floating-point thresholds are converted to float16 by round-to-nearest-even before comparison on the float16 path.

  The effective GT count is $k_{\mathrm{eff}} = \min(g, k)$. The responsible flag mask is $f[i] = \mathbb{1}[\phi[i] \ne 0]$, the positive sample mask is $h[i] = \mathbb{1}[M[i] > t_p]$, and the GT validity mask is $v[j] = \mathbb{1}[G[j] > t_m]$ (only GTs with $j < k_{\mathrm{eff}}$ participate in the fallback).

  - Step 3 threshold assignment:

    $$
    y_0[i] = \begin{cases} \mathrm{cast}_D(A[i]) + 1, & h[i] \cdot f[i] = 1 \\ a[i], & h[i] \cdot f[i] = 0 \end{cases}
    $$

  - Step 4 GT fallback: Let $y \leftarrow y_0$, and execute for $j = 0, 1, \dots, k_{\mathrm{eff}}-1$ in ascending order, with later writes overwriting earlier writes.

    $$
    \gamma = \mathrm{true}: \quad y[i] \leftarrow \mathrm{cast}_D(j + 1) \quad \text{if } v[j] = 1 \text{ and } O[j, i] =_D G[j] \text{ and } f[i] = 1
    $$

    $$
    \gamma = \mathrm{false}: \quad y[P[j]] \leftarrow \mathrm{cast}_D(j + 1) \quad \text{if } v[j] = 1 \text{ and } \phi[P[j]] = 1
    $$

  After Step 4, $y$ is the output `assigned_gt_inds_pos`: a positive integer is the 1-based index of the assigned GT (1..k), 0 means a negative sample, and -1 means ignored.

- Usage scenario: setting negative samples to 0, writing -1 for ignored positions, masking the IoU matrix, and row/column max/argmax reductions are all performed upstream. Step 1, Step 2, IoU calculation, and reductions are out of scope of this operator. The operator has no backward computation.

## Parameter Description

| Parameter name | Input/Output/Attr | Description | Data type | Data format |
| :--- | :--- | :--- | :--- | :--- |
| assigned_gt_inds | Input | Initial assignment state, corresponding to $a$ in the formula, with shape (n,): -1 means ignored, 0 means a negative sample; positions not written back retain their original values. The shape and dtype of the output `assigned_gt_inds_pos` follow this parameter. | FLOAT16, FLOAT32 | ND |
| overlaps | Input | Masked GT-anchor IoU matrix, corresponding to $O$ in the formula, with shape (k, n): axis 0 is the GT dimension k and axis 1 is the anchor dimension n; columns of non-responsible anchors are masked to -1 upstream. | Same as assigned_gt_inds | ND |
| box_responsible_flags | Input | Anchor responsible flag, corresponding to $\phi$ in the formula, with shape (n,); 0 means not responsible and 1 means responsible. Anchors with value 0 do not participate in Step 3 or in Step 4 write-back when gt_max_assign_all is true; when gt_max_assign_all is false, only anchors with value 1 are written back. | UINT8 | ND |
| max_overlaps | Input | Maximum value of overlaps along the GT axis (axis=0), corresponding to $M$ in the formula, with shape (n,); must be reduced from the same overlaps. | Same as assigned_gt_inds | ND |
| argmax_overlaps | Input | Argmax of overlaps along the GT axis (axis=0), corresponding to $A$ in the formula, with shape (n,), values in [0, k); Step 3 writes back A[i] + 1. | INT32 | ND |
| gt_max_overlaps | Input | Maximum value of overlaps along the anchor axis (axis=1), corresponding to $G$ in the formula, with shape (k,); must be reduced from the same overlaps. The equality comparison with overlaps in mode_1 depends on both having the same source and dtype. | Same as assigned_gt_inds | ND |
| gt_argmax_overlaps | Input | Argmax of overlaps along the anchor axis (axis=1), corresponding to $P$ in the formula, with shape (k,), values in [0, n); when gt_max_assign_all is false, writes back j + 1 at the anchor pointed to by P[j]. | INT32 | ND |
| num_gts | Input | Effective GT count, corresponding to $g$ in the formula, with shape (1,); the operator uses k_eff = min(g, k), and only GTs with j < k_eff participate in Step 4; value must be greater than or equal to 0. | INT32 | ND |
| pos_iou_thr | Attr | Positive sample IoU threshold, corresponding to $t_p$ in the formula; required attribute; the API does not validate its value range (typical YOLOv3 setting is 0.5); Step 3 writes back only when max_overlaps is strictly greater than this threshold and the anchor is responsible. | FLOAT32 | - |
| min_pos_iou | Attr | Minimum IoU threshold for GT fallback, corresponding to $t_m$ in the formula; required attribute; the API does not validate its value range (typical YOLOv3 setting is 0.0); Step 4 writes back only for GTs whose gt_max_overlaps is strictly greater than this threshold. | FLOAT32 | - |
| gt_max_assign_all | Attr | Step 4 write-back mode switch, corresponding to $\gamma$ in the formula; required attribute: when true, all responsible anchors whose IoU equals the maximum IoU of the GT are assigned to that GT (mode_1); when false, write-back occurs only at the anchor pointed to by gt_argmax_overlaps[j] and only when box_responsible_flags is exactly 1 (mode_0). | BOOL | - |
| assigned_gt_inds_pos | Output | Positive sample assignment result, corresponding to $y$ in the formula, with shape (n,): a positive integer is the 1-based index of the assigned GT (1..k), 0 means a negative sample, and -1 means ignored; positions not written back retain their original values from assigned_gt_inds. | Same as assigned_gt_inds | ND |

## Constraints

- Shapes: `overlaps` must be 2-D `(k, n)` with `1 ≤ k ≤ 255` and `n ≥ 1`; empty tensors are not supported for any input or output.
- Broadcast: Broadcasting between input tensors is not supported; n-side inputs are aligned by anchor index, and k-side inputs are aligned by GT index.
- Input values: the valid ranges of `argmax_overlaps`, `gt_argmax_overlaps`, and `num_gts` are guaranteed by the caller and are not validated by the operator; out-of-range behavior is undefined. `gt_max_overlaps` must not be recomputed from different data or precision; otherwise the equality comparison in mode_1 cannot be guaranteed.
- Attributes and special values: both `pos_iou_thr` and `min_pos_iou` comparisons are strictly greater-than; comparisons involving NaN evaluate to false.

## Calling Description

| Calling method | Sample code | Description |
| :--- | :--- | :--- |
| GE graph mode | - | Call the GridAssignPositive operator in graph mode through the [GridAssignPositive operator IR](op_graph/grid_assign_positive_proto.h). |
| PyTorch API | - | This operator package does not provide a PyTorch extension interface. |
