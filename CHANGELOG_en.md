# CHANGELOG

> This document records the important changes of each version. Versions are listed in reverse chronological order.

## v9.3.0-beta.1

- Source tag: [v9.3.0-beta.1](https://gitcode.com/cann/ops-cv/tags/v9.3.0-beta.1).
- For downloads and component compatibility, see the [CANN 9.3.0-beta.1 release notes (in Chinese)](https://gitcode.com/cann/release-management/blob/master/9.3.0-beta.1/release-notes.md).

### Highlights

- Added Ascend 950PR and 950DT support for RoiAlignRotated, RotatedFeatureAlign, and RotatedFeatureAlignGrad.
- ImageProjectiveTransform supports broadcasting one transform matrix across a batch of images, multiple fill modes, and dynamic shapes.
- Fixed an FP32 precision issue in ThreeInterpolate on Ascend 950PR and 950DT products.

## v9.2.0

The source tag is [v9.2.0](https://gitcode.com/cann/ops-cv/tags/v9.2.0). For downloads and component compatibility, see the [CANN 9.2.0 release notes](https://gitcode.com/cann/release-management/blob/master/9.2.0/release-notes_en.md).

- Added BatchMultiClassNonMaxSuppression, CombinedNonMaxSuppression, NonMaxSuppressionV7, SortedNMS, and RotatedOverlaps for Ascend 950PR and 950DT products.
- CombinedNonMaxSuppression adds FP16 support, relaxes the `iouThreshold` range and candidate box count limits, and improves reduction, data movement, and workspace usage.
- RoiPooling moved from ops-cv to ops-nn. Upgrade ops-nn to the matching version when using this operator to avoid conflicting operator prototype definitions.

## v9.1.0

[Source tag](https://gitcode.com/cann/ops-cv/tags/v9.1.0) · [CANN 9.1.0 release notes](https://gitcode.com/cann/release-management/blob/master/9.1.0/release-notes_en.md)

- Added Ascend 950PR and 950DT support for operators including GridSampler2DGrad, UpsampleTrilinear3d, and NMSWithMask.
- AIPP adds color space conversion between multiple formats and support for the dynamic AIPP path. GridSample2D adds BF16 support.
- Improved performance for ResizeNearestNeighborV2 in NCHW format and for GridSamplerGrad.

## v9.0.0

[Source tag](https://gitcode.com/cann/ops-cv/tags/v9.0.0) · [CANN 9.0.0 release notes](https://gitcode.com/cann/release-management/blob/master/9.0.0/release-notes_en.md)

- Added Ascend 950PR support for image operators including ResizeNearestNeighborV2 and its backward operator, UpsampleNearest, and UpsampleNearest3d.
- Added RoiPoolingWithArgMax, RoiPoolingGradWithArgMax, and Col2im for Ascend 950PR, along with ACLNN support for CIoU.
- Operator examples can be built and run in a simulator to verify Ascend 950PR support without physical hardware.

## v8.5.0

[Source tag](https://gitcode.com/cann/ops-cv/tags/v8.5.0) · [CANN 8.5.0 release notes (in Chinese)](https://gitcode.com/cann/release-management/blob/master/8.5.0/release-notes.md)

- Enhanced the ops-cv build system and reorganized the repository source layout.
- Fixed a missing `ops_cv` directory level in the installed AI Core operator path.

## v8.5.0-beta.1

Release date: 2025-12-30

The first Beta version v8.5.0-beta.1 of the ops-cv operators has been released.
This version introduces multiple new features, bug fixes, and performance improvements, and is still in the testing stage.
We sincerely welcome community feedback to further improve the stability and functional completeness of ops-cv.
For the usage, refer to the [official documentation](https://gitcode.com/cann/ops-cv/blob/master/README_en.md).

### 🔗 Version Address

[CANN 8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/)

```text
The version directories are described as follows:
├── aarch64                 # ARM CPU
│   ├── ops                  # ops operator package directory, used to archive operator subpackages
│   ├── ...
├── x86_64                   # X86 CPU
│   ├── ops                  # ops operator package directory, used to archive operator subpackages
│   ├── ...
```

### 📌 Version Compatibility

**Version compatibility between ops-cv subpackages, related components, and CANN versions**

| CANN subpackage version | Source code tag   | Compatible CANN version|
|--|--|--|
| [cann-ops-cv   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-cv/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-ops-math   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-math/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-ops-nn   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-nn/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-ops-transformer   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/ops-transformer/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-hccl   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/hccl/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |
| [cann-hixl   8.5.0-beta.1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/) | [v8.5.0-beta.1](https://gitcode.com/cann/hixl/tags/v8.5.0-beta.1) | CANN   8.5.0-beta.1 |

### 🚀 Key Features

- [Engineering capability] Plugin support for cv ONNX operators. ([#97](https://gitcode.com/cann/ops-cv/pull/97))
- [Engineering capability] Added compilation options such as oom, asan, mssanitizer, and build-type to provide engineering-level stability and debuggability. ([#62](https://gitcode.com/cann/ops-cv/pull/62), [#70](https://gitcode.com/cann/ops-cv/pull/70), [#80](https://gitcode.com/cann/ops-cv/pull/80))
- [Operator implementation] Image sampling and processing operators now support the Kirin X90 processor series products. ([#105](https://gitcode.com/cann/ops-cv/pull/105), [#125](https://gitcode.com/cann/ops-cv/pull/125))
- [Operator implementation] The three_interpolate_backward operator adds the deterministic computation feature. ([#39](https://gitcode.com/cann/ops-cv/pull/39))
- [Documentation optimization] Added QUICK_START and the offline compilation mode, and improved the development guides for the aicore, aicpu, and graph modes. ([#40](https://gitcode.com/cann/ops-cv/pull/40), [#156](https://gitcode.com/cann/ops-cv/pull/156))
- [Documentation optimization] Optimized the new operator contribution process in the contribution guide. ([#57](https://gitcode.com/cann/ops-cv/pull/57))
- [Performance optimization] Added the parallel operator compilation capability of asc_opc to improve compilation efficiency, and added ccache to reduce compilation time. ([#80](https://gitcode.com/cann/ops-cv/pull/80))

### 🐛 Bug Fixes

- Fixed the execution and invocation issue of the add_example sample operator. ([#16](https://gitcode.com/cann/ops-cv/issues/16))
- Fixed the issue where successful compilation was reported when a non-existent operator was compiled. ([#25](https://gitcode.com/cann/ops-cv/issues/25))
- Used constexpr to decorate if statements to enable compilation optimization. ([#32](https://gitcode.com/cann/ops-cv/issues/32))
