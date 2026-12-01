# 验证范围与结果 — demo5

2026-11-28，CANN9.1.0，Ascend910B4；最终生产版本`d5-final-candidate2`。使用生成ACLNN、私有安装及同源码编译的C++调用程序执行真实kernel。构建配置`ascend910b`、`ascend910_93`均成功。测试/构建最终退出码均为0，未以CPU调试或编译替代设备结果。

| 层次 | 实际执行 | 结果 |
|---|---:|---|
| Host UT | 41 | 全通过；shape/dtype/属性/容量/未知维/tiling/workspace/UB边界 |
| CPU kernel调试UT | 572 | 全通过；生产kernel类与独立像素BFS比较 |
| 比较器及套件入口UT | 8 | 全通过；错误映射/NaN/尾污染、注册遗漏和未知suite |
| 真实kernel套件 | 30 | 下表逐套记录，全部0失败/0跳过 |

| suite | 执行数（含4/8连通） | 失败 / 跳过 | 物理设备 |
|---|---:|---:|---:|
| full | 336 | 0 / 0 | 4 |
| large | 96 | 0 / 0 | 4 |
| exhaustive | 1024 | 0 / 0 | 4 |
| stability | 216 | 0 / 0 | 4 |
| pair_edges | 8324 | 0 / 0 | 4 |
| isolated | 104 | 0 / 0 | 4 |
| byte_domain | 144 | 0 / 0 | 4 |
| dispatch | 312 | 0 / 0 | 4 |
| uniform | 42 | 0 / 0 | 4 |
| density | 52 | 0 / 0 | 4 |
| geometry | 72 | 0 / 0 | 4 |
| threshold | 558 | 0 / 0 | 4 |
| micro | 154 | 0 / 0 | 4 |
| hybrid_routes | 96 | 0 / 0 | 4 |
| tile_edges_wide | 4160 | 0 / 0 | 4 |
| root_batch | 16 | 0 / 0 | 4 |
| thin_dispatch | 320 | 0 / 0 | 4 |
| heterogeneous_scale | 48 | 0 / 0 | 4 |
| line_seams | 2048 | 0 / 0 | 4 |
| isolated_random | 18 | 0 / 0 | 4 |
| line_vector | 36 | 0 / 0 | 4 |
| segment_geometry | 112 | 0 / 0 | 4 |
| small_uniform | 60 | 0 / 0 | 4 |
| edge_word | 16 | 0 / 0 | 4 |
| simple_line | 36 | 0 / 0 | 4 |
| static_matrix | 32 | 0 / 0 | 4 |
| prefix_reuse | 12 | 0 / 0 | 4 |
| prefix_masks | 8 | 0 / 0 | 4 |
| line_refinements | 624 | 0 / 0 | 4 |
| benchmark | 70 | 0 / 0 | 4 |

套件有重叠，不将相加结果称作互异场景数。每例检查labels双射、同映射整数stats、有限质心混合容差和NaN、完整容量尾部、重复与换地址确定性、输入只读、输入/输出64B守卫及workspace512B守卫。最大质心绝对误差为0.000289479185084929，每个有限元素均满足原定`abs(error)≤1e-4+1e-6*abs(reference)`；最大绝对误差不单独与atol比较。

新增line_refinements覆盖256/257/383/384/4095/4096两轴、4/5/8/9/16/17个游程、均匀/混合前缀、尾位图和回退。CPU新增240组参数，独立检查真实生产路径；不放宽判据追求通过。

## 覆盖率与验证边界

全量UT前归档本算子旧gcda，再用现有GCC11.4 gcov JSON收集新计数。下表仅为Host与CPU调试覆盖率，不等于NPU管线/缓存路径覆盖。

| 生产文件 | 覆盖/可执行行 | 行覆盖率 |
|---|---:|---:|
| connected_components_with_stats_infershape.cpp | 27/28 | 96.43% |
| connected_components_with_stats_tiling.cpp | 91/95 | 95.79% |
| connected_components_with_stats.h | 1302/1322 | 98.49% |
| connected_components_with_stats_tile.h | 631/634 | 99.53% |

未覆盖行号与分支计数保存在`reports/coverage-d5-final-candidate2/summary.json`。未安装lcov或升级共享依赖；不能声称100%路径覆盖。平台CI、CLA、OAT及SIG评审不属于本地通过结论。

新增套件曾因公共入口注册遗漏调用默认套件，OpenCV第一轮实际528而预期1248，被数量检查拒绝（退出1，全部排除）。修复注册并新增两项入口测试后，新基线实际1248配置通过。此前C16/C17专用生成器的实机624例不受该入口问题影响。历史失败采集、性能退化和回退候选均保留，未计为成功demo。

## 版本证据与复现

`tests/README.md`提供可执行构建、UT、设备ST及OpenCV benchmark命令。每份设备JSON记录实际vendor、加载API/tiling库、源码hash及逐例输入hash。支持目录`references/d5-final-candidate2-final-manifest.json`绑定最终交付源码、两个SoC包和安装文件；实际执行包为`runtime/install-d5-final-candidate2/vendors/ccstats_cv`。工作区build_out不作为加载版本依据。

真实性能另见[性能记录](performance.md)；原始测试及每阶段退出码保留于支持目录，旧demo4及失败候选不覆盖。
