# GridUnnormal arch35 Kernel切分场景

本设计补充合法接口输入进入Tiling后的路径。可用AIV核数和单核UB容量来自平台。输入的shape、dtype、format等接口约束仍适用。因子定义见[02_test_factors.yaml](02_test_factors.yaml)，可执行的切分关系见[04_constraints.py](04_constraints.py)，因子依赖见[05_topology.md](05_topology.md)。

## 从输入形状到每核工作量

设`T`为grid存储形状的元素总数，`C`为可用AIV核数，`B`为单核UB字节数，`d`为输入元素字节数。FP16取2，FP32取4。grid、assist和diff均按输入dtype双缓冲，position按INT32双缓冲。因此每元素需要`E = 6*d + 8`字节，分别为20和32。

1. Host要求`C > 0`且`B > 0`。预留8192字节后，至少要能容纳64个元素。如果`B - 8192 < 64*E`，Tiling失败，包括空张量。其余情况下，每块最多处理`F = 64 * floor((B - 8192) / (64*E))`个元素。Tiling下发的`ubFactor`为F，`ioBufferBytes`为F*d，`posBufferBytes`为F*4。
2. 若`T = 0`，Host下发`perCoreNum = 0`、`blockDim = 1`。Kernel的`coreLen = 0`，直接返回。
3. 若`T > 0`，每核名义长度`P = ceil(T/C)`。实际启动核数`K = clamp(ceil(T/P), 1, C)`，Host将P写入`perCoreNum`、K写入`blockDim`。两次向上取整均用商与非零余数计算。对合法正整数T、C，取整结果本就在闭区间内。覆盖点为K=1、1<K<C和K=C。
4. 已启动的第i核（从0开始）处理半开区间`[i*P, min((i+1)*P, T))`。前K−1核长度为P，末核长度为`L = T - (K-1)*P`。仅当L<P时出现短尾核。
5. 对长度为n的非空核，以F为步长迭代`ceil(n/F)`次。完整块长F，若`n % F > 0`，最后一块长`n % F`。每次CopyIn、Compute、CopyOut处理相同区间。尾核和尾块分别由L与P、n与F的关系决定。`align_corners`选择计算公式，两种取值使用相同的切分方法。

源码入口见[Host Tiling](../../../../op_host/arch35/grid_unnormal_tiling_arch35.cpp)的`CalcUbFactor`、`FillEmptyTiling`、`FillNormalTiling`，以及[Kernel](../../../../op_kernel/arch35/grid_unnormal.h)的`Init`、`Process`。

## 场景和用例的对应关系

R9校验UB容量和64元素对齐，R10校验核数与核区间，R11校验各核块数与余数。这三个编号用于切分专项。切分因子由已满足接口约束的输入派生，不限制算子的公共输入范围。

| 场景 | 已有或定向用例 | 预期 |
|---|---|---|
| 空输入 | Host `tiling_empty_tensor`等四个空形状用例 | K=1，P=0，核内迭代0次 |
| 启动部分核 | Host `tiling_fp32_align_false`，C=48、T=60 | P=2，K=30。T大于C也可能少用核 |
| 使用全部核且末核较短 | Host `tiling_fp16_align_true`，C=48、T=131072 | P=2731，K=48，末核2715，F=12672 |
| 单核多轮并带尾块 | Kernel `test_case_fp32_align_false`，测试指定C=1、T=200、F=64 | 64+64+64+8 |
| 一个核、一个完整块、多个完整块 | 定向因子：C=1、T=6；或C=4、B=12288、FP32、T=512/1024 | 第一组K=1。后两组K=4，每核分别恰好处理1个和2个128元素的完整块 |
| 多轮同时带短尾核与尾块 | 定向因子：C=4、B=12288，FP32/T=1026或FP16/T=1538 | FP32普通核为128+128+1，尾核128+127。FP16普通核为192+192+1，尾核192+191 |

可查阅已在仓内的[Host用例](../../../ut/op_host/arch35/test_grid_unnormal_tiling.cpp)和[Kernel用例](../../../ut/op_kernel/test_grid_unnormal.cpp)。定向因子采用`[1,1,T/2,2]`作为两个输入的形状。

## 设备对照

CANN 9.3.0、Ascend950DT_9592上，运行时可用AIV核数为72，平台UB查询结果为253952字节。下表列出GE图的节点名。九组均校验了两个输出的形状、类型及全部元素。启动核数来自msprof的`Block Num`，核内的块长按R9–R11推导。

| 节点名 | dtype / T | 实测启动核数 | 形状命中的路径 |
|---|---|---:|---|
| empty | FP32 / 0 | 无设备任务记录 | GE返回两个空输出；空输入的Host下发值由Host用例验证 |
| small | FP16 / 2 | 2 | 每核1个元素 |
| spread / last_core | FP32 / 74，FP16 / 142 | 37 / 71 | P=2，所有活动核等长 |
| exact_ub_fp32 / exact_ub_fp16 | FP32 / 552960，FP16 / 884736 | 均为72 | 每核恰好一整块，F分别为7680和12288 |
| multi_exact | FP32 / 1105920 | 72 | 每核恰好两整块 |
| multi_tail_fp32 | FP32 / 552962 | 72 | 前71核为7680+1，末核为7611 |
| multi_tail_fp16 | FP16 / 884738 | 72 | 前71核为12288+1，末核为12219 |

## 冻结设计的用例映射

对2026-10-26的GridUnnormal设计导出（任务`upload-20261026060212-grid-unnormal-4596f050`），用C=72、B=253952映射kernel通路的531条L0/L1记录。FP32的F=7680，FP16的F=12288。计数按声明的形状和类型推算，按条件分别计数，同一用例可覆盖多个条件。原批次没有逐核跟踪数据。

| 路径条件 | 记录数 | 用例举例 |
|---|---:|---|
| T=0 | 32 | L0_empty_009 |
| 1<K<C / K=C | 404 / 95 | L0_001 / L0_003 |
| 非空核等长 / 短尾核 | 346 / 153 | L0_002 / L0_001 |
| 至少一核长度小于F | 493 | L0_001 |
| 至少一核长度大于F且带尾块 | 6 | FP16的L1_011、257、258；FP32的L1_489、490、491 |
| 非空K=1、某核恰好一整块、某核恰好多个整块 | 各0 | 由C=1定向因子、exact_ub_fp32、multi_exact补足 |

换平台时使用该平台的可用AIV核数和实际UB字节数重新求解。可用核数或UB变化可能使同一输入命中不同路径。

## 复核步骤

在本目录运行下列命令，`ST_SCRIPTS`指向CannbotHarness的`ascendc-st-design/scripts`。固定哈希种子以复现拓扑的显示顺序。

```bash
PYTHONHASHSEED=0 python3 "$ST_SCRIPTS/generate_factor_values.py" 02_test_factors.yaml \
    --constraints 04_constraints.py --topology-out /dev/stdout --validate --sample-size 256 --seed 42
```

也可用标准Python复核一个具体形状。下例对应板测节点`multi_tail_fp32`。

```bash
python3 - <<'CHECK'
import runpy

partition = runpy.run_path("04_constraints.py")["partition"]
result = partition((1, 1, 276481, 2), "float32", 72, 253952)
assert (result["used_cores"], result["per_core"], result["ub_factor"]) == (72, 7681, 7680)
assert (result["max_core_tiles"], result["last_core_tiles"], result["last_core_len"]) == (2, 1, 7611)
CHECK
```
