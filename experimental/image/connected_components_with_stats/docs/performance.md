# ConnectedComponentsWithStats性能报告 — demo5

2026-11-28，最终版本`d5-final-candidate2`，Ascend910B4物理4号、CANN9.1.0，调用主线程固定CPU0–7。完整计算包含count、labels、stats和centroids。优先对比外部同功能OpenCV，再列同设备历史版本；未发现可运行的外部完整等价Ascend实现。CPU/NPU时间比不是融合加速比。

## 外部同功能比较

复用同服务器OpenCV5.0.0，Kunpeng-920，CPU0–7，预先固定DEFAULT算法1/8线程；主矩阵另测SAUF/BBDT。全部CPU输出经独立golden验证，shape、输入SHA256和K与NPU逐项匹配。CPU输出为动态K行、FP64质心；本算子为固定C行、FP32质心。主比较使用较轻的OpenCV原生时间；固定C清零/拷贝和FP32转换的适配时间单独保存，不把它当作原生库必需开销。

CPU基线复用先前已校验记录，新增一维基线在本轮采集；NPU各版本均在本轮同卡重测。共享服务器不承诺CPU或NPU独占。CPU每配置两轮，每轮2预热+5测量，复用输出并核对地址。主矩阵420配置、小图308、薄图640、新一维1248配置全部通过，0失败/跳过；新一维基线中的160个NPU焦点场景形成320配置匹配子集。不同矩阵有重叠，不能把均值混为一个整体收益。

2160×3840，8连通；两轮样本中位数，单位ms：

| 分布 | K | OpenCV原生1线程 | OpenCV原生8线程 | NPU kernel | NPU event | NPU端到端 |
|---|---:|---:|---:|---:|---:|---:|
| checker | 2 | 40.4558 | 8.4098 | 0.4931 | 0.5359 | 7.8112 |
| full | 2 | 52.6415 | 10.3328 | 0.1373 | 0.1732 | 7.2119 |
| islands | 2073601 | 88.3448 | 371.3267 | 1.4222 | 1.4611 | 9.5328 |
| random10 | 530600 | 71.1281 | 86.3302 | 9.6644 | 9.6948 | 15.7639 |
| random50 | 27260 | 110.6568 | 22.5151 | 11.1968 | 11.2313 | 17.7827 |
| snake | 2 | 43.7517 | 8.8485 | 0.5613 | 0.6010 | 8.2256 |
| zero | 1 | 39.1487 | 7.2348 | 0.1392 | 0.1483 | 8.0261 |

| 矩阵 | 场景数 | OpenCV线程 | 原生CPU/NPU端到端几何均值 | NPU端到端更快项数 |
|---|---:|---:|---:|---:|
| main | 70 | 1 | 1.3402× | 53 |
| main | 70 | 8 | 1.0928× | 31 |
| micro | 154 | 1 | 0.2694× | 25 |
| micro | 154 | 8 | 0.4408× | 23 |
| thin | 320 | 1 | 0.2337× | 44 |
| thin | 320 | 8 | 0.4314× | 82 |
| focus新增子集 | 160 | 1 | 0.0969× | 0 |
| focus新增子集 | 160 | 8 | 0.2560× | 40 |

随机50%的2160×3840、8连通、K=27260是重要慢例：kernel 11.1968ms，端到端17.7827ms，OpenCV8线程原生22.5151ms，CPU/NPU端到端比1.2661×。小图启动、Host查询和固定C容量D2H会削弱端到端收益；不以kernel优势替代端到端结论。

## 同设备版本回归

main为5个尺寸×7种分布×4/8连通共70例；micro154、thin320与focus320覆盖小图、薄图、一维证明及回退。demo4为上一封存版本；C1为优化主算法基线；C12（d5-final-candidate1）为最后两项改动前组合。所有比较使用同一最终C++调用程序、同一物理卡、相同输入及接口，正反两轮执行。最终源代码改变后重新完成全部回归，未借用早期候选计时作为最终值。

加速比=对照/当前，>1为更快。稳定改善/退化要求两轮各自耗时都下降/上升超过5%；几何均值按相同完整矩阵计算。

| 矩阵 | 场景数 | 对照 | kernel几何均值 | event几何均值 | 端到端几何均值 | 稳定改善 / 退化 |
|---|---:|---|---:|---:|---:|---:|
| main | 70 | d5-combined-c1-keys | 1.0046× | 0.9940× | 1.0098× | 2 / 0 |
| main | 70 | demo4-final | 3.1191× | 2.3608× | 1.4376× | 70 / 0 |
| micro | 154 | d5-combined-c1-keys | 1.0072× | 0.9929× | 0.9820× | 3 / 4 |
| micro | 154 | demo4-final | 3.6500× | 2.2917× | 1.5350× | 144 / 2 |
| thin | 320 | d5-combined-c1-keys | 1.0634× | 1.0811× | 1.0006× | 72 / 2 |
| thin | 320 | d5-final-candidate1 | 1.0083× | 1.0691× | 1.0258× | 8 / 0 |
| thin | 320 | demo4-final | 4.2755× | 3.0366× | 1.9419× | 268 / 31 |
| focus | 320 | d5-final-candidate1 | 1.2328× | 1.1234× | 1.0103× | 144 / 4 |

末两项试验为扩大简短游程上限4→8，以及复用均匀前缀证明过程中生成的完整尾位图。合并版相对C12，在预先定义的C16目标60例上kernel耗时下降53.21%，两轮均超过5%改善60例；C17目标116例下降33.84%，稳定改善116例。这两个目标集合有重叠，不能相加，也不能把组合收益分别归因给单项。

独立试验中，C16目标60例下降45.26%，但4个257像素、9个游程回退场景慢约10%–16%；C17目标116例下降17.20%，完整thin矩阵基本持平。最终所有回退场景仍纳入，以下展示两轮稳定退化中的最差项（完整数值在CSV）：

| 矩阵 | 场景 | 连通 | 对照 | 最终kernel ms | 耗时增加 |
|---|---|---:|---|---:|---:|
| thin | thin-dispatch-last_pair-4x4095 | 8 | demo4-final | 0.04775 | 62.19% |
| thin | thin-dispatch-last_pair-2x2048 | 8 | demo4-final | 0.03128 | 59.43% |
| thin | thin-dispatch-last_pair-4x4095 | 4 | demo4-final | 0.02656 | 57.72% |
| thin | thin-dispatch-last_pair-4x4096 | 4 | demo4-final | 0.02613 | 56.19% |
| thin | thin-dispatch-last_pair-2x2048 | 4 | demo4-final | 0.02239 | 54.52% |
| thin | thin-dispatch-last_pair-4x4096 | 8 | demo4-final | 0.04467 | 53.24% |
| thin | thin-dispatch-last_pair-2x2047 | 8 | demo4-final | 0.03079 | 51.90% |
| thin | thin-dispatch-last_pair-2x2047 | 4 | demo4-final | 0.02223 | 47.90% |
| thin | thin-dispatch-last_pair-2048x2 | 8 | demo4-final | 0.12245 | 41.69% |
| thin | thin-dispatch-last_pair-16x4096 | 8 | demo4-final | 0.05301 | 40.98% |

以下补列小图及最后两项试验的稳定退化：

| 矩阵 | 场景 | 连通 | 对照 | 最终kernel ms | 耗时增加 |
|---|---|---:|---|---:|---:|
| micro | micro-snake-129x131 | 4 | demo4-final | 0.06201 | 15.97% |
| micro | micro-snake-127x129 | 4 | demo4-final | 0.06047 | 14.22% |
| focus | line-refine-mixed-runs9-1x257 | 8 | d5-final-candidate1 | 0.01400 | 14.01% |
| focus | line-refine-mixed-runs9-257x1 | 8 | d5-final-candidate1 | 0.01393 | 13.44% |
| focus | line-refine-mixed-runs9-257x1 | 4 | d5-final-candidate1 | 0.01397 | 12.57% |
| focus | line-refine-mixed-runs9-1x257 | 4 | d5-final-candidate1 | 0.01392 | 12.44% |

## Profiling与剩余瓶颈

主矩阵第一轮PipeUtilization独立采集，560条本算子任务完整；每场景统计5次有效调用的AIV计数器中位数。MIX_AIC任务名不代表使用Cube，读取实际AIV字段，不把重叠管线比例相加成总耗时。2160×3840、8连通：

| 分布 | AIV scalar | AIV vector | AIV MTE2 | AIV MTE3 |
|---|---:|---:|---:|---:|
| zero | 51.7% | 3.5% | 8.3% | 33.0% |
| full | 58.0% | 3.9% | 9.1% | 25.3% |
| checker | 72.9% | 4.1% | 4.3% | 7.8% |
| islands | 91.4% | 4.3% | 1.5% | 2.1% |
| random10 | 90.1% | 0.2% | 0.3% | 0.8% |
| random50 | 86.9% | 0.5% | 1.1% | 2.1% |
| snake | 75.1% | 2.9% | 4.1% | 8.3% |

标量计数器包括查根、控制和统计等工作，聚合比例不能精确拆给某个函数；GM依赖查根、分层合并后期并行度下降仍可能限制吞吐。完整无边证明降低孤立图的并查集成本；高碎片随机图依然需要真实等价合并。最后两项通过减少一维回退/重复位图生成降低目标耗时，没有从这些聚合指标推导未经实测的加速承诺。

## 计时、波动与限制

无profiler的event和端到端每轮2预热+5统计，共10样本；端到端包括H2D、workspace查询、提交、同步、完整容量D2H，不含初始tensor分配、golden、守卫及文件IO，首次workspace分配位于预热调用。event可能包含调度间隔，不能自动称为纯kernel。

独立msprof采集按每场景任务序列核对数量和设备：main/micro/thin为2预热+5测量+1新分配确定性复验（8条任务），focus为5预热+20测量+1确定性复验（26条）。两轮全部有效测量样本合并取中位数；缺任务、错误设备或旧包采集拒绝，不填0。kernel与event来自不同采集，微小差值不作精确开销归因。

本轮占用查询284次、查询错误0次、外部进程观测0条。进程/显存存在不证明计算重叠，定期未检出也不证明独占；未自动丢弃慢样本。最终版本两轮kernel中位数差异超过5%的场景为：main 3/70；micro 34/154；thin 6/320；focus 2/320。调用窗与占用重叠、全部样本/min/max在支持目录保留；小幅单轮收益不作为稳定提升。

动态16/32行分块、内容分派、分层合并、SoA根记录、两行OR矩阵、均匀/孤立完整证明、一维分核及最后两项复用共同构成当前实现。没有改输出容量、整数语义、质心容差或引入950专属能力来追求性能。仍有GM父链访问、后期合并并行度和固定容量搬运成本；按本轮完成两项试验后准备提交的范围收敛，不声称理论上不存在其他优化。

## 复现与证据

focus320由CSV中`scope=focus`的`case_id/connectivity`确定，输入来自公开的micro、thin_dispatch、line_vector、simple_line和line_refinements套件；按这些ID选取并核对input_sha256可重建相同焦点矩阵。

[逐例性能CSV](performance.csv)包含864条带scope的记录；套件重叠不作互异场景计数。main/micro/thin外部匹配完整，focus仅新160子集有本次外部数据，其余空字段表示该子集范围外，绝非零耗时。接口与资源说明见[设计](design.md)，可执行ST与OpenCV命令见`tests/README.md`。

支持目录`reports/demo5-final-performance/`保留JSON、CSV、每scope外部比较及占用窗；原始event/profile报告和PROF目录保留在`reports/d5-final-candidate2-device4-*`。`scripts/reproduce_demo5.sh <新标签> <获准健康卡号>`用封存包重测main/micro/thin；焦点两项的前后数据、原始源码标识及裁决在迭代记录中。使用显式私有vendor和最终manifest，不能以build_out代替交付包。
