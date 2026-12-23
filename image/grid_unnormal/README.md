# GridUnnormal

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | √ |

## 功能说明

GridUnnormal用于GridSample的坐标反归一化。对于`grid`中的每个归一化坐标$g$，取`assist`中对应的输入尺寸$s$，得到采样坐标$p$。`position`是$p$向下取整得到的整数位置，`diff`是$p$的小数部分。

$$
p =
\begin{cases}
\dfrac{g + 1}{2}(s - 1), & \texttt{align\_corners} = \mathrm{true} \\
\dfrac{g + 1}{2}s - \dfrac{1}{2}, & \texttt{align\_corners} = \mathrm{false}
\end{cases}
$$

$$
\mathrm{position} = \lfloor p \rfloor, \qquad \mathrm{diff} = p - \lfloor p \rfloor
$$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|---|---|---|---|---|
| `grid` | 输入 | 归一化采样坐标。 | `FLOAT16`、`FLOAT` | ND |
| `assist` | 输入 | 每个坐标对应的输入尺寸，形状和数据类型与`grid`相同。 | `FLOAT16`、`FLOAT` | ND |
| `diff` | 输出 | 采样坐标的小数部分，形状和数据类型与`grid`相同。 | `FLOAT16`、`FLOAT` | ND |
| `position` | 输出 | 采样坐标向下取整得到的位置，形状与`grid`相同。 | `INT32` | ND |
| `align_corners` | 属性 | 指定角点对齐方式，默认为`false`。 | `BOOL` | - |

## 约束说明

- 支持静态形状、动态形状及构图时秩未知的输入。形状确定后，两个输入均为四维张量，形状为`[batch, height, width, 2]`。输入之间不支持广播。该图接口未约定非连续视图的行为。
- 输入元素总数为0时，两个输出均为空张量。
- 输入必须为有限值。采样坐标$p$按FP32精度计算，其整数位置须满足$-2^{31} \le \lfloor p \rfloor < 2^{31}$。例如，当`grid`为1时，`assist`可取的最大FP32值为`2147483520`。`2147483647`会舍入为$2^{31}$，使整数位置越界。

## 调用说明

GridUnnormal通过图引擎（Graph Engine，GE）图模式调用。图接口见[算子原型](op_graph/grid_unnormal_proto.h)。构图和运行步骤可参考[调用样例](examples/arch35/test_geir_grid_unnormal.cpp)和《[算子快速调用指南](../../docs/zh/invocation/quick_op_invocation.md)》。

运行样例需要可访问设备0的Ascend 950、960DT环境、匹配的驱动、CANN Toolkit、包含GridUnnormal的算子包和`g++`。样例使用CANN安装目录中的下列头文件目录和共享库。

| 依赖 | 安装目录下的位置 |
|---|---|
| 头文件目录 | `include`、`include/graph`、`include/ge`、`opp/built-in/op_proto/inc` |
| 共享库 | `lib64/libgraph.so`、`lib64/libge_runner.so`、`lib64/libgraph_base.so`、`lib64/libge_compiler.so` |

在ops-cv仓库根目录执行以下命令，并按实际安装位置调整第一行的路径。

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --run_example grid_unnormal graph --soc=ascend950
```

成功时，样例打印`RunGraph success, outputs=2`。两个输出各有60个元素，显示的前四个`diff`均为`0.750000`，前四个`position`均为`2`。GE调用失败时，可查看标准错误中的返回状态和可用诊断信息。该图接口未约定固定的算子专属ACL错误码。
