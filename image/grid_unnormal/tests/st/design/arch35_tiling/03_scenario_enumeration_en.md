# GridUnnormal kernel partitioning on arch35

This design covers tiling for inputs that satisfy the operator's shape, dtype and format requirements. The platform supplies the available AIV core count and the UB capacity per core. See the [test factors](02_test_factors.yaml), [executable partition rules](04_constraints.py) and [factor dependency topology](05_topology_en.md).

## From input shape to work per core

Let `T` be the number of elements in the storage shape of grid, `C` the available AIV core count, `B` the UB capacity per core in bytes, and `d` the input element width in bytes (2 for FP16 and 4 for FP32). Double buffering grid, assist and diff at the input dtype, and position at INT32, requires `E = 6*d + 8` bytes per element (20 for FP16 and 32 for FP32).

1. The host requires `C > 0` and `B > 0`. After reserving 8192 bytes, the UB must fit at least 64 elements. Tiling fails if `B - 8192 < 64*E`, including for empty inputs. Otherwise the tile capacity is `F = 64 * floor((B - 8192) / (64*E))` elements. The host sets `ubFactor` to F, `ioBufferBytes` to F*d and `posBufferBytes` to F*4.
2. For `T = 0`, the host sets `perCoreNum = 0` and `blockDim = 1`. The kernel returns when it sees `coreLen = 0`.
3. For `T > 0`, the nominal length per core is `P = ceil(T/C)`. The host launches `K = clamp(ceil(T/P), 1, C)` cores and writes P to `perCoreNum` and K to `blockDim`. Both ceiling divisions use the quotient and a nonzero-remainder check. For positive integer T and C, the computed count is already within the clamp bounds. Coverage includes K=1, 1<K<C and K=C.
4. Active core i, indexed from 0, handles the half-open interval `[i*P, min((i+1)*P, T))`. The first K−1 cores each handle P elements. The last core handles `L = T - (K-1)*P` elements and is shorter exactly when L<P.
5. A core with n positive elements takes `ceil(n/F)` iterations with stride F. Full tiles contain F elements. If `n % F > 0`, the final tile contains `n % F` elements. CopyIn, Compute and CopyOut cover the same interval in each iteration. Compare L with P to identify a short last core and n with the tile capacity to identify a partial final tile. Both values of `align_corners` use the same partition and select their respective arithmetic formulas.

See `CalcUbFactor`, `FillEmptyTiling` and `FillNormalTiling` in [host tiling](../../../../op_host/arch35/grid_unnormal_tiling_arch35.cpp), and `Init` and `Process` in the [kernel](../../../../op_kernel/arch35/grid_unnormal.h).

## Mapping scenarios to cases

R9 checks UB capacity and 64-element alignment. R10 checks the number of cores and their intervals. R11 checks tile counts and remainders. These three rules derive partition metadata from valid inputs and preserve the operator's public input domain.

| Scenario | Existing or targeted case | Expected partition |
|---|---|---|
| Empty input | Four host cases including `tiling_empty_tensor` | K=1, P=0 and 0 iterations |
| Subset of cores active | Host `tiling_fp32_align_false`, C=48, T=60 | P=2, K=30. A subset can suffice even when T exceeds C |
| All cores active with a short last core | Host `tiling_fp16_align_true`, C=48, T=131072 | P=2731, K=48, last length 2715, F=12672 |
| Single core with multiple iterations and a partial final tile | Kernel `test_case_fp32_align_false`, C=1, T=200, F=64 | 64+64+64+8 |
| Single core, one full tile, multiple full tiles | Targeted factors with C=1 and T=6, or C=4, B=12288, FP32 and T=512/1024 | K=1 in the first case. The latter two use K=4 with exactly 1 and 2 full tiles of 128 elements per core, respectively |
| Multiple iterations with a short last core and a partial tile | Targeted factors with C=4, B=12288 and FP32/T=1026 or FP16/T=1538 | FP32 uses 128+128+1 on regular cores and 128+127 on the last. FP16 uses 192+192+1 and 192+191, respectively |

The [host cases](../../../ut/op_host/arch35/test_grid_unnormal_tiling.cpp) and [kernel cases](../../../ut/op_kernel/test_grid_unnormal.cpp) are in the repository. The targeted factors use shape `[1,1,T/2,2]` for both inputs.

## Device measurements

On Ascend950DT_9592 with CANN 9.3.0, the runtime reported 72 available AIV cores and the platform reported 253952 bytes of UB per core. All nine GE graphs checked the shape, dtype and every element of both outputs. Active core counts come from the msprof `Block Num` field. Per-core tile lengths are derived from R9–R11.

| Graph node | dtype / T | Observed active cores | Partition selected by the shape |
|---|---|---:|---|
| empty | FP32 / 0 | No device task recorded | GE returned two empty outputs. The host tests verify empty-input tiling data |
| small | FP16 / 2 | 2 | 1 element per core |
| spread / last_core | FP32 / 74, FP16 / 142 | 37 / 71 | P=2, all active cores have equal lengths |
| exact_ub_fp32 / exact_ub_fp16 | FP32 / 552960, FP16 / 884736 | 72 each | Exactly one full tile per core, with F=7680 and F=12288, respectively |
| multi_exact | FP32 / 1105920 | 72 | Exactly two full tiles per core |
| multi_tail_fp32 | FP32 / 552962 | 72 | 7680+1 on the first 71 cores, 7611 on the last |
| multi_tail_fp16 | FP16 / 884738 | 72 | 12288+1 on the first 71 cores, 12219 on the last |

## Mapping the frozen design export

The GridUnnormal export dated 2026-10-26 (task `upload-20261026060212-grid-unnormal-4596f050`) contains 531 kernel L0/L1 records. The mapping uses C=72 and B=253952, giving F=7680 for FP32 and F=12288 for FP16. Counts are derived from declared shapes and dtypes. Each condition is counted independently, so a case can appear in several rows. Per-core traces were unavailable for the original batch.

| Condition | Records | Example cases |
|---|---:|---|
| T=0 | 32 | L0_empty_009 |
| 1<K<C / K=C | 404 / 95 | L0_001 / L0_003 |
| Equal nonempty core lengths / short last core | 346 / 153 | L0_002 / L0_001 |
| At least one core shorter than F | 493 | L0_001 |
| At least one core longer than F with a partial final tile | 6 | FP16 L1_011, 257, 258 and FP32 L1_489, 490, 491 |
| Nonempty K=1, exactly one full tile on a core, or multiple full tiles on a core with zero remainder | 0 each | Covered by the targeted C=1 factors, exact_ub_fp32 and multi_exact, respectively |

When moving to another platform, recompute the mapping with its available AIV core count and UB capacity. Either quantity can change the partition selected for the same input.

## Reproducing the checks

Run the following command from this directory with `ST_SCRIPTS` pointing to CannbotHarness's `ascendc-st-design/scripts`. The fixed hash seed reproduces the ordering in the topology report.

```bash
PYTHONHASHSEED=0 python3 "$ST_SCRIPTS/generate_factor_values.py" 02_test_factors.yaml \
    --constraints 04_constraints.py --topology-out /dev/stdout --validate --sample-size 256 --seed 42
```

The following standard Python check reproduces the partition for the device node `multi_tail_fp32`.

```bash
python3 - <<'CHECK'
import runpy

partition = runpy.run_path("04_constraints.py")["partition"]
result = partition((1, 1, 276481, 2), "float32", 72, 253952)
assert (result["used_cores"], result["per_core"], result["ub_factor"]) == (72, 7681, 7680)
assert (result["max_core_tiles"], result["last_core_tiles"], result["last_core_len"]) == (2, 1, 7611)
CHECK
```
