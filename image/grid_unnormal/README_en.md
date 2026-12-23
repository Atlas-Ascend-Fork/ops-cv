# GridUnnormal

English | [简体中文](./README.md)

## Product Support

| Product | Supported |
| :--- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | √ |

## Function Description

GridUnnormal converts normalized GridSample coordinates to sampling coordinates. For each normalized coordinate $g$ in `grid`, let $s$ be the corresponding input size in `assist` and $p$ the resulting sampling coordinate. `position` is the integer part obtained by rounding $p$ down, and `diff` is its fractional part.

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

## Parameter Description

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
|---|---|---|---|---|
| `grid` | Input | Normalized sampling coordinates. | `FLOAT16`, `FLOAT` | ND |
| `assist` | Input | Input size for each coordinate. Its shape and data type must match `grid`. | `FLOAT16`, `FLOAT` | ND |
| `diff` | Output | Fractional part of the sampling coordinate. Its shape and data type match `grid`. | `FLOAT16`, `FLOAT` | ND |
| `position` | Output | Sampling coordinate rounded down. Its shape matches `grid`. | `INT32` | ND |
| `align_corners` | Attribute | Selects the corner alignment mode. Defaults to `false`. | `BOOL` | - |

## Constraints

- The inputs support static shapes, dynamic shapes, and an unknown rank at graph construction time. Once known, both input shapes must be `[batch, height, width, 2]`. Broadcasting is unsupported. The graph interface does not define behavior for noncontiguous views.
- If the inputs have zero elements, both outputs are empty tensors.
- Inputs must be finite. The sampling coordinate $p$ is evaluated at FP32 precision, and its integer position must satisfy $-2^{31} \le \lfloor p \rfloor < 2^{31}$. For example, when `grid` is 1, the largest supported FP32 `assist` value is `2147483520`. An input of `2147483647` rounds to $2^{31}$ and puts the integer position outside the supported range.

## Invocation Description

Use GridUnnormal in Graph Engine (GE) graph mode. See the [operator prototype](op_graph/grid_unnormal_proto.h) for the graph interface. To build and run the graph, see the [example](examples/arch35/test_geir_grid_unnormal.cpp) and the [operator invocation guide](../../docs/en/invocation/quick_op_invocation.md).

The example requires an Ascend 950 or Ascend 960DT environment with access to device 0, a compatible driver, the CANN Toolkit, an operator package containing GridUnnormal, and `g++`. The following paths are relative to the CANN installation directory.

| Dependency | Location |
|---|---|
| Header directories | `include`, `include/graph`, `include/ge`, `opp/built-in/op_proto/inc` |
| Shared libraries | `lib64/libgraph.so`, `lib64/libge_runner.so`, `lib64/libgraph_base.so`, `lib64/libge_compiler.so` |

From the ops-cv repository root, run the following commands, adjusting the first path for your CANN installation.

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --run_example grid_unnormal graph --soc=ascend950
```

On success, the example prints `RunGraph success, outputs=2`. Both outputs have 60 elements. The first four values shown are `0.750000` for `diff` and `2` for `position`. If a GE call fails, check standard error for the return status and any available diagnostic. This graph interface does not specify a fixed operator-specific ACL error code.
