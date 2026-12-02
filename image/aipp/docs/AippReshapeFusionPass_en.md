# AippReshapeFusionPass

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:39:54.921Z pushedAt=2026-11-25T07:55:34.732Z nl=2 -->

## Function

This pass executes after shape inference (InferShape) during graph compilation to correct the input/output description information of Aipp operators.

For an Aipp node in the network, its images input is usually described by the size and format of the feature map after AIPP processing, which does not match the actual layout of the input source graph. This pass parses the AIPP configuration (JSON format) in the Aipp node aipp\_config\_path attribute, rewrites the images input description to the actual source graph description, and synchronizes the format and size information to the features output, ensuring that subsequent memory allocation and data movement follow the actual source graph layout.

The processing characteristics of this pass are as follows:

- It does not delete, add, or replace any node. It only rewrites the input/output description and attributes of the Aipp node itself, without changing the graph structure.
- Aipp nodes that already have the has\_infered\_verified attribute are skipped, ensuring that this pass can be executed repeatedly.
- When no Aipp node to be processed exists in the graph, the graph remains unchanged.

## Rewrite Mode

Based on the value of aipp\_mode in the AIPP configuration, there are two rewrite modes: static AIPP and dynamic AIPP.

- Static AIPP: The source graph size and format are fully determined at compile time.
- Dynamic AIPP: The source graph size can only be determined at runtime. At compile time, only the maximum number of bytes of the input image max\_src\_image\_size is known.

The rules for each rewrite item in the two modes are as follows:

| Rewrite item | Static AIPP | Dynamic AIPP |
| --- | --- | --- |
| Shape of images input | NCHW/NHWC layout: {N, srcH, srcW, C};NC1HWC0\_C04 layout: {N, C1, srcH, srcW, C0} | {1, max\_src\_image\_size} |
| Format of images input | NCHW/NHWC layout is rewritten to NHWC;NC1HWC0\_C04 layout keeps the original format | NHWC |
| dtype of images input | Determined by input\_format. See the following table for the correspondence. | UINT8 |
| Size of images input | Converted from input\_format and the source graph size. See the following table for the correspondence. | max\_src\_image\_size |
| Format and size of features output | The format inherits the format of the images input before rewriting, and the size is rewritten to the actual source graph size. | The format inherits the format of the images input before rewriting, and the size remains unchanged. |
| Shape and dtype of features output | Remain unchanged | Remain unchanged |
| Node attribute | Writes input\_dims and has\_infered\_verified | Only writes has\_infered\_verified |

Under static AIPP, the number of channels C, dtype, and size of the images input, as well as the written input\_dims, are all determined by input\_format. The complete correspondence is as follows:

| input\_format | Number of channels C | dtype after rewrite | Size after rewrite (bytes) | input\_dims |
| --- | --- | --- | --- | --- |
| YUV420SP\_U8 | 3 | UINT8 | N×3×H×W/2 | {N, 3H/2, W, 1} |
| XRGB8888\_U8, ARGB8888\_U8, AYUV444\_U8 | 4 | UINT8 | N×4×H×W | {N, H, W, 4} |
| RGB888\_U8 | 3 | UINT8 | N×3×H×W | {N, H, W, 3} |
| YUV400\_U8 | 1 | UINT8 | N×H×W | {N, H, W, 1} |
| YUYV\_U8 | 3 | UINT8 | N×2×H×W | {N, H, W, 2} |
| YUV422SP\_U8 | 3 | UINT8 | N×2×H×W | {N, 2H, W, 1} |
| NC1HWC0DI\_FP16 | 3 | FLOAT16 | N×C1×H×W×4×2 | {N, H, W, 3} |
| NC1HWC0DI\_S8 | 3 | INT8 | N×C1×H×W×4 | {N, H, W, 3} |
| RAW10, RAW12, RAW16 | 1 | UINT16 | N×H×W×2 | {N, H, W, 1} |
| RAW24 | 1 | UINT32 | N×H×W×4 | {N, H, W, 1} |
| RGB16 | 3 | UINT16 | N×H×W×3 | {N, H, W, 3} |
| RGB20, RGB24 | 3 | UINT32 | N×H×W×3 | {N, H, W, 3} |
| RGB8\_IR | 4 | UINT8 | N×H×W×4 | {N, H, W, 4} |
| RGB16\_IR | 4 | UINT16 | N×H×W×4 | {N, H, W, 4} |
| RGB24\_IR | 4 | UINT32 | N×H×W×4 | {N, H, W, 4} |

In the table, N is the batch dimension, H/W is the source graph height/width, and C1 is the C1 dimension in the NC1HWC0\_C04 layout of the images input. The number of channels C is used for shape rewriting only when the images input layout is NCHW/NHWC.

Supplementary notes:

- The shape and format rewriting also applies to the corresponding origin shape/origin format.
- Under static AIPP, the source graph height/width (srcH/srcW) takes the configuration item src\_image\_size\_h/src\_image\_size\_w first. If it is not configured, the H/W in the images input description is used.
- input\_dims is the NHWC logical size of the source graph, used by the ACL API side.
- Under dynamic AIPP, only when the images input has a 4-dimensional shape range is it rewritten to [{1, 1}, {1, max\_src\_image\_size}]. Otherwise, it remains unchanged.

## Constraints

- Only Aipp-type nodes are processed. Other nodes are not affected.
- The aipp\_config\_path attribute must exist and its content must be a valid JSON object. The aipp\_mode field is mandatory, and its value only supports static or dynamic.
- Static AIPP constraints:
    - The format of the images input only supports NCHW, NHWC, or NC1HWC0\_C04. The NCHW/NHWC layout has at least 4 dimensions, and the NC1HWC0\_C04 layout has at least 5 dimensions.
    - input\_format is a mandatory configuration item and only supports the values listed in the following table.
- Dynamic AIPP constraints:
    - max\_src\_image\_size must be greater than 0.
    - The images input does not support the unknown rank (shape [-2]) use case.
- If the configuration is invalid or the above constraints are not met, graph compilation reports an error.

The input\_format values supported by static AIPP:

| Category | input\_format value |
| --- | --- |
| YUV | YUV420SP\_U8, YUV422SP\_U8, YUV400\_U8, YUYV\_U8, AYUV444\_U8 |
| RGB | RGB888\_U8, XRGB8888\_U8, ARGB8888\_U8, RGB16, RGB20, RGB24 |
| RAW | RAW10, RAW12, RAW16, RAW24 |
| IR | RGB8\_IR, RGB16\_IR, RGB24\_IR |
| DI | NC1HWC0DI\_FP16, NC1HWC0DI\_S8 |

## Applicable Products

<!-- npu="950" id1 -->
Ascend 950PR&950DT products
<!-- end id1 -->
