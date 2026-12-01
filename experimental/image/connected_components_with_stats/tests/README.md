# 验证与复现

本目录所有数值测试调用同一个Ascend C生产实现。Host UT验证shape、类型、属性、容量、workspace和UB；CPU kernel UT用独立像素BFS比较生产kernel类；设备ST通过新包生成的ACLNN调用，以SciPy像素连通标记和int64矩统计作为独立参考。

```bash
# 仓库根，已激活现有CANN
bash build.sh -u --ophost --experimental --ops=connected_components_with_stats --soc=ascend910b -j8
GTEST_FILTER="*CcStats*" bash build.sh -u --opkernel --experimental --ops=connected_components_with_stats --soc=ascend910b -j8
# 构建、私有安装见算子README；按实际使用的物理设备编号调整。
export ASCEND_RT_VISIBLE_DEVICES=0
export ASCEND_CUSTOM_OPP_PATH=/absolute/private/install/vendors/ccstats_cv
bash experimental/image/connected_components_with_stats/tests/run_device.sh /absolute/output --suite full --connectivity 4 8
```

`ASCEND_RT_VISIBLE_DEVICES`用于选择单张物理设备，取值为非负十进制编号。上例选择物理设备0；运行前使用设备管理工具确认所选设备健康、空闲且已授权。

C++示例初始化时检查可见设备数量和物理/逻辑编号的双向映射，随后通过`aclrtSetDevice(0)`使用对应的逻辑设备0。

选卡入口离线回归：

```bash
python3 -m unittest discover -s experimental/image/connected_components_with_stats/tests -p test_device_selection.py -v
```

该回归通过编译器、示例程序和Python进程的测试替身，检查Shell启动入口的选卡参数传递及输入校验。

设备脚本编译并运行C++示例，再运行Python ST。Python依赖numpy/scipy，优先使用已有环境。`run.py --library <上述输出>/libccstats_runner.so --output <结果.json>`支持以下套件：

| suite | 每种连通性场景数 | 覆盖 |
|---|---:|---|
| smoke | 15 | 小图和跨条带冒烟 |
| full | 168 | 单像素/单行列、非对齐宽、全零/全前景、对角、棋盘格、边界、蛇形、孤岛、随机和非0/1值 |
| large | 48 | 4096²、2160x3840、4096x1、1x4096的12种分布 |
| exhaustive | 512 | 3x3全部二值图 |
| stability | 108 | 4个种子×3个尺寸×3种密度×原图/双向翻转/转置 |
| isolated | 52 | 大图孤立性判定、阈值两侧、单边/跨核/跨64位边界和正常回退 |
| pair_edges | 4162 | 4×3全图穷举，以及跨64位边界嵌入；覆盖两行区间连接 |
| benchmark | 35 | 5个尺寸×7种分布，仍执行完整正确性验证 |

附加套件由同目录`st/extra_cases.py`提供，可用同一`--suite`入口执行；它们包含未采用优化的反例，仍可验证相同数学语义。

| suite | 每种连通性场景数 | 覆盖 |
|---|---:|---|
| byte_domain | 72 | 非0/1字节及完整uint8取值 |
| dispatch | 156 | 核数/路由门槛 |
| uniform | 21 | 大图均匀证明及反例 |
| density | 26 | 不同前景密度 |
| geometry | 36 | 窄宽与非方形几何 |
| threshold | 279 | 快速路径阈值及接缝 |
| micro | 77 | 小图性能与回退 |
| hybrid_routes | 48 | 条带/二维块选择 |
| tile_edges_wide | 2080 | 二维块边界和宽尾块 |
| root_batch | 8 | 统计批次与局部根数边界 |
| thin_dispatch | 160 | 一维及薄二维输入 |
| heterogeneous_scale | 24 | 非均匀分布与规模 |
| line_seams | 1024 | 一维分核接缝 |
| isolated_random | 9 | 不规则孤立点 |
| line_vector | 18 | 一维位图与尾部 |
| segment_geometry | 56 | 分段复杂度和实际块高 |
| small_uniform | 30 | 小图完整证明及末字节反例 |
| edge_word | 8 | 邻接边拒绝的字边界 |
| simple_line | 18 | 1/4/5段一维图与回退 |
| static_matrix | 16 | 百万像素门槛与矩阵模式 |
| prefix_reuse | 6 | 首行前缀和行边界 |
| prefix_masks | 4 | 均匀前缀、后部非均匀反例 |
| line_refinements | 312 | 4/5/8/9/16/17区段、前缀类型、位图尾部、低密度随机和回退 |

重复调用包含不同分配地址再运行，验证确定性；所有输入/输出分配前后64B守卫、workspace前后512B守卫、输入只读、输出全容量尾部均检查。计数/标签/整数stats严格相等；标签允许一一映射，stats和质心使用同一映射。NaN单独检查，有限质心采用README固定容差。脚本拒绝零执行，失败返回非零，JSON记录执行数/失败数/跳过数及实际加载库路径和hash。不同套件有重叠，不将其总和称为独立场景数。

## Benchmark

```bash
python experimental/image/connected_components_with_stats/tests/st/run.py   --library /absolute/output/libccstats_runner.so --suite benchmark --connectivity 4 8   --repeats 7 --output /absolute/benchmark.json
```

每个case前2次作为预热，统计后5次；至少复测一轮。保存全部样本和输入分布/K。`event_ms`是设备事件区间，不能等同纯kernel；`end_to_end_ms`包含H2D、workspace查询、kernel提交、同步、完整容量D2H，首轮还包括workspace分配，不含tensor分配、golden和守卫检查。纯设备任务耗时使用CANN msprof的op_summary，按任务名称核对本算子并剔除预热；示例/额外确定性调用不得混入计时样本。使用同设备、同数据、同接口契约比较；外部完整同功能实现优先作为比较对象；当前使用现有OpenCV CPU，并明确区分跨设备时间与NPU版本回归。

覆盖率可通过现有GCC的gcov JSON查看，避免为报告安装共享依赖。本地精确统计范围与结果见docs/validation.md；执行框架的额外非本算子测试不计入本算子数量。

对两轮原始benchmark JSON及一次msprof矩阵生成可复核的CSV/JSON：

```bash
python tests/summarize_benchmark.py --baseline old-round1.json old-round2.json \
  --candidate new-round1.json new-round2.json --profile /absolute/PROF-directory \
  --profile-cases profiled-cases.json --output /absolute/summary
```

从算子目录运行。脚本要求双方场景集合/shape/K相同、所有测试通过；按执行顺序核对每case的8个设备任务（7次计时+1次另分配确定性复验），只统计第3至7次，拒绝缺失/额外任务和错误物理设备。无效结果不填0。

## OpenCV外部同功能基线

使用现有、具有cv2/numpy/scipy的CPU环境运行，不安装共享依赖：

```bash
python tests/benchmark_opencv.py --reuse-outputs --cpu-affinity 0,1,2,3,4,5,6,7 --output /absolute/opencv.json
python tests/compare_opencv.py --npu new-round1.json new-round2.json \
  --opencv /absolute/opencv.json --kernel-summary /absolute/summary/performance.json \
  --output /absolute/external-summary
```

原生计时调用完整connectedComponentsWithStatsWithAlgorithm，默认算法1线程/8线程作为预先固定主比较；SAUF/BBDT为补充算法。每组两轮、每轮2预热+5测量，输入hash必须与NPU完全相同，独立golden验证label映射及统计。`--reuse-outputs`复用原生输出数组并检查地址，避免将CPU反复分配与NPU复用输出混为一谈。另记录转换FP32质心并填充固定C容量的适配时间。原生FP64/K输出与本接口FP32/C输出差异明确列示，CPU与NPU的比值不称为融合加速比。

CPU原生计时为主比较；固定容量适配使用全C清零，NPU只清[K,C)，因此适配计时仅作附加场景，不用于夸大原生库开销。保留固定1/8线程结果及SAUF/BBDT补充，不按case选择有利基线。

CPU小图/细长图对比也使用相同可移植输入：

```bash
python tests/benchmark_opencv.py --suite micro --algorithms DEFAULT --reuse-outputs \
  --cpu-affinity 0,1,2,3,4,5,6,7 --output /absolute/opencv-micro.json
python tests/benchmark_opencv.py --suite thin_dispatch --algorithms DEFAULT --reuse-outputs \
  --cpu-affinity 0,1,2,3,4,5,6,7 --output /absolute/opencv-thin.json
```

硬件性能比较应固定物理设备、输入和调用程序；进程/显存占用不等同于实际计算重叠。保留调用时间窗与全部样本，复核短时占用和轮次波动。任务缺失或初始化失败的profiler采集不可用于正式加速比；小幅收益不能稳定复现时标为未确认。

新增一维区段/尾部专项也可使用`benchmark_opencv.py --suite line_refinements --algorithms DEFAULT --reuse-outputs --cpu-affinity 0,1,2,3,4,5,6,7 --output /absolute/opencv-line.json`比较完整同名算子。
