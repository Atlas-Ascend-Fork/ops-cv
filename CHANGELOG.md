# CHANGELOG

> 本文档记录各版本的重要变更，版本按时间倒序排列。

## v9.3.0-beta.1

- 源码标签：[v9.3.0-beta.1](https://gitcode.com/cann/ops-cv/tags/v9.3.0-beta.1)。
- 安装下载和组件配套关系见 [CANN 9.3.0-beta.1 版本说明](https://gitcode.com/cann/release-management/blob/master/9.3.0-beta.1/release-notes.md)。

### 主要变更

- RoiAlignRotated、RotatedFeatureAlign 和 RotatedFeatureAlignGrad 新增 Ascend 950PR 和 950DT 系列产品支持。
- ImageProjectiveTransform 支持将同一个变换矩阵广播到一批图像，并支持多种填充模式和动态 Shape。
- 修复 ThreeInterpolate 在 Ascend 950PR 和 950DT 系列产品上的 FP32 计算精度问题。

## v9.2.0

源码标签为 [v9.2.0](https://gitcode.com/cann/ops-cv/tags/v9.2.0)。安装下载和组件配套关系见 [CANN 9.2.0 版本说明](https://gitcode.com/cann/release-management/blob/master/9.2.0/release-notes.md)。

- Ascend 950PR 和 950DT 系列产品新增 BatchMultiClassNonMaxSuppression、CombinedNonMaxSuppression、NonMaxSuppressionV7、SortedNMS 和 RotatedOverlaps 算子。
- CombinedNonMaxSuppression 新增 FP16 支持，放宽 `iouThreshold` 取值范围及候选框数量限制，并优化归约、数据搬运和 Workspace 使用。
- RoiPooling 从 ops-cv 迁移至 ops-nn。使用该算子时需配套升级 ops-nn，避免算子原型定义冲突。

## v9.1.0

[源码标签](https://gitcode.com/cann/ops-cv/tags/v9.1.0) · [CANN 9.1.0 版本说明](https://gitcode.com/cann/release-management/blob/master/9.1.0/release-notes.md)

- GridSampler2DGrad、UpsampleTrilinear3d 和 NMSWithMask 等算子新增 Ascend 950PR 和 950DT 支持。
- AIPP 新增多种格式之间的色域转换和动态 AIPP 通路支持。GridSample2D 新增 BF16 支持。
- 优化 ResizeNearestNeighborV2 在 NCHW 格式下的性能和 GridSamplerGrad 的性能。

## v9.0.0

[源码标签](https://gitcode.com/cann/ops-cv/tags/v9.0.0) · [CANN 9.0.0 版本说明](https://gitcode.com/cann/release-management/blob/master/9.0.0/release-notes.md)

- ResizeNearestNeighborV2 及其反向算子、UpsampleNearest 和 UpsampleNearest3d 等图像算子新增 Ascend 950PR 支持。
- 新增面向 Ascend 950PR 的 RoiPoolingWithArgMax、RoiPoolingGradWithArgMax 和 Col2im，并支持通过 ACLNN 调用 CIoU。
- 算子样例支持在仿真环境中编译和运行，便于在没有真机时验证 Ascend 950PR 适配。

## v8.5.0

[源码标签](https://gitcode.com/cann/ops-cv/tags/v8.5.0) · [CANN 8.5.0 版本说明](https://gitcode.com/cann/release-management/blob/master/8.5.0/release-notes.md)

- 增强 ops-cv 编译构建能力，优化仓库代码结构。
- 修复算子包安装后 AI Core 算子目录缺少 `ops_cv` 层级的问题。

## v8.5.0-beta.1

发布日期：2025-12-30

ops-cv算子首个Beta版本v8.5.0-beta.1现已发布。
本版本引入了多项新增特性、问题修复及性能改进，目前仍处于测试阶段。
我们诚挚欢迎社区反馈，以进一步提升ops-cv的稳定性和功能完备性。
使用方式请参阅[官方文档](https://gitcode.com/cann/ops-cv/blob/master/README.md)。

### 🔗 版本地址

[CANN 8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/)

```text
版本目录说明如下：
├── aarch64                 # CPU为ARM类型
│   ├── ops                  # ops算子包目录，用于归档算子子包
│   ├── ...
├── x86_64                   # CPU为X86类型
│   ├── ops                  # ops算子包目录，用于归档算子子包
│   ├── ...
```

### 📌 版本配套

**ops-cv子包及相关组件与CANN版本配套关系**

| CANN子包版本 | 版本源码标签   | 配套CANN版本|
|--|--|--|
| [cann-ops-cv   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-cv/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-ops-math   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-math/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-ops-nn   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-nn/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-ops-transformer   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-transformer/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-hccl   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/hccl/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-hixl   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/hixl/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |

### 🚀 关键特性

- 【工程能力】cv类onnx算子插件支持。([#97](https://gitcode.com/cann/ops-cv/pull/97))
- 【工程能力】增加编译选项oom、asan、mssanitizer、build-type等工程级稳定性与可调试性能力。([#62](https://gitcode.com/cann/ops-cv/pull/62)、[#70](https://gitcode.com/cann/ops-cv/pull/70)、[#80](https://gitcode.com/cann/ops-cv/pull/80))
- 【算子实现】图像采样与处理算子新增对Kirin X90处理器系列产品支持。([#105](https://gitcode.com/cann/ops-cv/pull/105)、[#125](https://gitcode.com/cann/ops-cv/pull/125))
- 【算子实现】three_interpolate_backward算子新增确定性计算特性。([#39](https://gitcode.com/cann/ops-cv/pull/39))
- 【资料优化】增加QUICK_START，离线编译模式，aicore/aicpu/graph模式下开发指南完善。([#40](https://gitcode.com/cann/ops-cv/pull/40)、[#156](https://gitcode.com/cann/ops-cv/pull/156))
- 【资料优化】优化贡献指南中新算子贡献流程。([#57](https://gitcode.com/cann/ops-cv/pull/57))
- 【性能优化】增加asc_opc算子并行编译能力，优化编译效率；增加ccache，优化编译时长。([#80](https://gitcode.com/cann/ops-cv/pull/80))

### 🐛 问题修复

- add_example样例算子执行调用问题修复。([#16](https://gitcode.com/cann/ops-cv/issues/16))
- 修复编译不存在算子时提示编译成功问题。([#25](https://gitcode.com/cann/ops-cv/issues/25))
- 使用constexpr修饰if开启编译优化。([#32](https://gitcode.com/cann/ops-cv/issues/32))
