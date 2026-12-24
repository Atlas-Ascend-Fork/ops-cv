# RoiExtractor

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                            |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                      |    √     |
| <term>Atlas A3系列产品</term>                                 |    ×     |
| <term>Atlas A2系列产品</term>                                 |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                        |    ×     |
| <term>Atlas推理系列产品</term>                                |    ×     |
| <term>Atlas训练系列产品</term>                                |    ×     |

## 功能说明

- 算子功能：多级特征图RoI特征提取（mmdetection `SingleRoIExtractor` 映射）。按RoI尺寸将其分配到FPN的
  某一层级特征图上，在该层做坐标映射与bin划分，逐采样点双线性插值后取平均，输出各RoI的池化特征。

- 计算公式：

$$
lvl = \mathrm{clamp}\big(\#\{k < L : 2^k \cdot finest\_scale < roi\_size\} - 1,\ 0,\ L-1\big), \quad roi\_size = \sqrt{\max\big((x_1-x_0)(y_1-y_0),\ 0\big)}
$$

$$
y(n, c, ph, pw) = \frac{1}{gw \cdot gh} \sum_{iy=0}^{gh-1} \sum_{ix=0}^{gw-1} \mathrm{bilinear}\big(F_{lvl},\ x_0 s - \tfrac{1}{2} + (pw + \tfrac{ix+0.5}{gw}) \cdot bw,\ y_0 s - \tfrac{1}{2} + (ph + \tfrac{iy+0.5}{gh}) \cdot bh\big)
$$

其中：

- $s$ 为该层 `spatial_scale`；$bw = \max((x_1-x_0)s,\ 1)/pooled\_width$，$bh$ 同理（`max(·,1)` 退化RoI保护）。
- 采样网格 $gw \times gh$：`sample_num > 0` 时取该值，否则自适应 $\lceil bw \rceil \times \lceil bh \rceil$（下限1）；
  超出截断上限（单轴/单bin/总预算三重约束，见约束说明）时按整除规则压缩 `gh`。
- 采样坐标越界时clamp到 $[0, W-1]$ / $[0, H-1]$（边界外推）。
- `aligned=false` 时无 $-\frac{1}{2}$ 半像素偏移。
- 层级区间为左开右闭 $(2^k \cdot finest\_scale,\ 2^{k+1} \cdot finest\_scale]$（TIK真值语义）。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :----- | :------------- | :--- | :------- | :------- |
| features | 输入 | 多级特征图TensorList（DYNAMIC_INPUT，1~4层），逻辑NCHW `[N, C, H_l, W_l]`（ND format），各层dtype/C一致、H/W逐层不同 | FLOAT16、FLOAT | ND |
| rois | 输入 | RoI框，ND `(N, 5) = [batch_idx, x0, y0, x1, y1]`（batch_idx越界clamp）或`(N, 4)`（batch_idx恒0，legacy兼容），坐标为原图坐标系浮点值 | FLOAT16、FLOAT | ND |
| index | 可选输入 | 融合配套OPTIONAL_INPUT（int32），kernel忽略不参与计算 | INT32 | ND |
| y | 输出 | 池化特征，NCHW `[N, C, pooled_height, pooled_width]`（ND format），dtype与features一致 | FLOAT16、FLOAT | ND |
| finest_scale | 属性 | 最细层级基准尺寸（层级区间按$2^k \cdot finest\_scale$划分），默认值56 | INT | - |
| roi_scale_factor | 属性 | IR保留属性，不参与计算，默认值0 | FLOAT | - |
| spatial_scale | 属性 | 各层坐标映射比例，长度须等于层数L，默认值{1/4, 1/8, 1/16, 1/32} | LIST_FLOAT | - |
| pooled_height | 属性 | 输出池化高，默认值7 | INT | - |
| pooled_width | 属性 | 输出池化宽，默认值7 | INT | - |
| sample_num | 属性 | 每bin采样点数；0为自适应$\lceil bin \rceil$。实际网格受三重截断约束，超限时不再是$sn \times sn$，默认值0 | INT | - |
| pool_mode | 属性 | 池化模式，仅支持"avg"，默认值"avg" | STRING | - |
| aligned | 属性 | 半像素对齐（$-0.5$偏移），默认与legacy REG_OP一致，默认值true | BOOL | - |

## 约束说明

- 属性与容量公开值域

| 项 | 公开值域/上限 | 行为 |
| -- | ---- | ---- |
| finest_scale | ≥ 1 | 非正值报错 |
| spatial_scale | 各元素 > 0 | NaN/非正值报错 |
| pooled_height / pooled_width | [1, 4096] | 域外报错 |
| sample_num | [0, 46340] | 域外报错（网格乘法int32安全线） |
| features各层 | dtype一致、N/C一致 | 不一致报错 |
| 元素总量 | 输出 ≤ 2e8，单层 ≤ 5e8 | 超限tiling拒绝 |
| shape各维 | int32范围 | 超限tiling拒绝 |
| 自适应采样网格 | 单轴上限65535 | 病态坐标（超大bin）按上限截断（公开截断语义） |

- 其他约束

| 约束项 | 规格 |
| ------ | ---- |
| dtype | fp16 / fp32（features与rois一致，fp16输入升fp32计算域） |
| 层数L | 1 ~ 4 |
| rois末维 | 4 / 5（其他值报错shape_mismatch） |
| pool_mode | 仅"avg"（其他值报错attribute_value_out_of_range） |
| 采样网格 | 单轴 ≤ 65535，单bin总数gw·gh ≤ 65535，整算子总采样 ≤ 1e11（单bin上限随输出规模动态收紧；超限截断，golden同规则） |
| features N=0 | 仅允许配合rois N=0（rois>0时tiling拒绝） |
| TilingKey | dtype模式（0=fp32 / 1=fp16）；rois末维与shape由TilingData运行期承载，不进key |

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|----------|----------|------|
| GE图模式 | [算子IR](op_graph/roi_extractor_proto.h) | 通过算子IR（`REG_OP(RoiExtractor)`）构图调用，输入/输出/属性定义见参数说明 |
| ONNX导入 | [ONNX插件](../../common/src/framework/roi_extractor_onnx_plugin.cpp) | ONNX图中的RoiExtractor节点经仓内插件解析导入GE图 |
| aclnn API | 不提供 | 本算子注册为 `aclnn_exclude`，无aclnn调用通路 |

## 实现说明

- arch35（Ascend 950PR/950DT）SIMT实现：核间按RoI均衡切分，核内256线程按输出元素划分，GM直读直写。
- 大坐标精度包：Dekker two-product（fmaf残差）/精确商/三级小量域拆分/Kahan补偿累加，位置精度 ~1e-7，
  在sx0~700量级下仍满足fp32 rtol 1e-4（相对float64 golden）。
- 测试：ttk双模式（GEIR + kernel）L0 6例 + L1 23例全通过（fp16/fp32 × 末维4/5 × L1~L4 ×
  动态shape × 属性变体 × determinism 3次bitwise）；L2 4条负向用例按设计禁用
  （`is_enabled=False`），拒绝路径经UT回归（ParamCheck报错点逐一核对）。
