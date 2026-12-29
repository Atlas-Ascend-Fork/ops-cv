# GridAssignPositive

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：GridAssignPositive（目录与包名`grid_assign_positive`）是目标检测训练阶段的正样本分配算子，在屏蔽后的GT（Ground Truth，真值）-anchor IoU（Intersection over Union，交并比）矩阵及其行、列最大值与argmax结果之上，先执行Step 3阈值分配，再执行Step 4 GT兜底写回，输出每个anchor的分配结果。

- 计算公式：

  记$a$为`assigned_gt_inds`，$O$为`overlaps`，$\phi$为`box_responsible_flags`，$M$为`max_overlaps`，$A$为`argmax_overlaps`，$G$为`gt_max_overlaps`，$P$为`gt_argmax_overlaps`，$g$为`num_gts[0]`，$t_p$为`pos_iou_thr`，$t_m$为`min_pos_iou`，$\gamma$为`gt_max_assign_all`，$D$为主数据类型（float16或float32）。全部比较在类型$D$的数值域内进行；浮点阈值在float16路径参与比较前按舍入到最近偶数转换为float16。

  有效GT数$k_{\mathrm{eff}} = \min(g, k)$，负责标志掩码$f[i] = \mathbb{1}[\phi[i] \ne 0]$，正样本掩码$h[i] = \mathbb{1}[M[i] > t_p]$，GT有效性掩码$v[j] = \mathbb{1}[G[j] > t_m]$（仅$j < k_{\mathrm{eff}}$的GT参与兜底）。

  - Step 3阈值分配：

    $$
    y_0[i] = \begin{cases} \mathrm{cast}_D(A[i]) + 1, & h[i] \cdot f[i] = 1 \\ a[i], & h[i] \cdot f[i] = 0 \end{cases}
    $$

  - Step 4 GT兜底：令$y \leftarrow y_0$，对$j = 0, 1, \dots, k_{\mathrm{eff}}-1$按升序依次执行，后写覆盖先写。

    $$
    \gamma = \mathrm{true}: \quad y[i] \leftarrow \mathrm{cast}_D(j + 1) \quad \text{若 } v[j] = 1 \text{ 且 } O[j, i] =_D G[j] \text{ 且 } f[i] = 1
    $$

    $$
    \gamma = \mathrm{false}: \quad y[P[j]] \leftarrow \mathrm{cast}_D(j + 1) \quad \text{若 } v[j] = 1 \text{ 且 } \phi[P[j]] = 1
    $$

  完成Step 4后，$y$即为输出`assigned_gt_inds_pos`：正整数为所分配GT的1-based索引（1..k），0为负样本，-1为忽略。

- 使用场景：负样本置0、忽略位写-1、IoU矩阵屏蔽以及行、列max/argmax规约均由上游完成；Step 1、Step 2、IoU计算与规约不在本算子范围内。算子不含反向计算。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| assigned_gt_inds | 输入 | 初始分配状态，对应公式中$a$，shape为(n,)：-1表示忽略，0表示负样本；未被写回的位置保持原值输出。输出`assigned_gt_inds_pos`的shape与dtype跟随该参数。 | FLOAT16、FLOAT32 | ND |
| overlaps | 输入 | 屏蔽后的GT-anchor IoU矩阵，对应公式中$O$，shape为(k, n)：轴0为GT维k，轴1为anchor维n；非负责anchor所在列由上游屏蔽为-1。 | 与assigned_gt_inds保持一致 | ND |
| box_responsible_flags | 输入 | anchor负责标志，对应公式中$\phi$，shape为(n,)，约定取值0表示不负责、1表示负责；取值为0的anchor不参与Step 3与gt_max_assign_all为true时的Step 4写回，gt_max_assign_all为false时仅取值为1的anchor被写回。 | UINT8 | ND |
| max_overlaps | 输入 | overlaps沿GT轴（axis=0）的最大值，对应公式中$M$，shape为(n,)，须由同一份overlaps规约得到。 | 与assigned_gt_inds保持一致 | ND |
| argmax_overlaps | 输入 | overlaps沿GT轴（axis=0）的argmax，对应公式中$A$，shape为(n,)，取值须在[0, k)内；Step 3写回值为A[i] + 1。 | INT32 | ND |
| gt_max_overlaps | 输入 | overlaps沿anchor轴（axis=1）的最大值，对应公式中$G$，shape为(k,)，须由同一份overlaps规约得到；mode_1下与overlaps的相等比较依赖两者同源、同类型。 | 与assigned_gt_inds保持一致 | ND |
| gt_argmax_overlaps | 输入 | overlaps沿anchor轴（axis=1）的argmax，对应公式中$P$，shape为(k,)，取值须在[0, n)内；gt_max_assign_all为false时在P[j]指向的anchor写回j + 1。 | INT32 | ND |
| num_gts | 输入 | 有效GT数，对应公式中$g$，shape为(1,)；算子内取k_eff = min(g, k)，只有j < k_eff的GT参与Step 4，取值须不小于0。 | INT32 | ND |
| pos_iou_thr | 属性 | 正样本IoU阈值，对应公式中$t_p$，必选属性，接口不校验取值范围（YOLOv3典型配置为0.5）；Step 3仅在max_overlaps严格大于该阈值且anchor负责时写回。 | FLOAT32 | - |
| min_pos_iou | 属性 | GT兜底最小IoU阈值，对应公式中$t_m$，必选属性，接口不校验取值范围（YOLOv3典型配置为0.0）；Step 4仅对gt_max_overlaps严格大于该阈值的GT执行写回。 | FLOAT32 | - |
| gt_max_assign_all | 属性 | Step 4写回模式开关，对应公式中$\gamma$，必选属性：true时把IoU等于该GT最大IoU且负责的全部anchor分配给该GT（mode_1）；false时仅在gt_argmax_overlaps[j]指向的anchor且box_responsible_flags恰为1时写回（mode_0）。 | BOOL | - |
| assigned_gt_inds_pos | 输出 | 正样本分配结果，对应公式中$y$，shape为(n,)：正整数为所分配GT的1-based索引（1..k），0为负样本，-1为忽略；未被写回的位置保持assigned_gt_inds的原值。 | 与assigned_gt_inds保持一致 | ND |

## 约束说明

- 形状：`overlaps`必须为2维`(k, n)`且`1 ≤ k ≤ 255`、`n ≥ 1`；所有输入与输出均不支持空Tensor。
- 广播：不支持输入张量之间的广播，n侧输入按anchor下标对齐，k侧输入按GT下标对齐。
- 输入取值：`argmax_overlaps`、`gt_argmax_overlaps`、`num_gts`的合法取值范围由调用方保证，算子不校验，越界时行为未定义；`gt_max_overlaps`不得由不同数据或不同精度重新计算，否则mode_1的相等比较结果无法保证。
- 属性与特殊值：`pos_iou_thr`与`min_pos_iou`的比较均为严格大于；NaN参与比较时结果为假。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | - | 通过[GridAssignPositive算子IR](op_graph/grid_assign_positive_proto.h)构图方式调用GridAssignPositive算子。 |
| PyTorch API | - | 本算子包未提供PyTorch扩展接口。 |
