# ConnectedComponentsWithStats

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term> | × |
| <term>Atlas A3训练系列产品/Atlas A3推理系列产品</term> | √ |
| <term>Atlas A2训练系列产品/Atlas A2推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

产品表对应`ascend910b`、`ascend910_93`构建配置。

## 功能说明

对二维二值图像进行连通域标记，同时输出连通域数量、面积、外接框和质心。非零uint8像素统一视为前景；支持4/8连通，默认8。全部标记、等价合并、重编号及统计均在Ascend C生产kernel中完成。

| 项目 | 契约 |
|---|---|
| image | 连续ND、uint8、[H,W]；1 ≤ H,W ≤ 4096；单张单通道 |
| connectivity | int64属性，4或8，默认8 |
| num_labels | Device int32 [1]，K包含背景，即使背景不存在也保留其编号 |
| labels | int32 [H,W]；背景0，前景连续编号1..K-1 |
| stats | int32 [C,5]；字段依次left, top, width, height, area |
| centroids | float32 [C,2]；字段依次x,y，坐标原点为左上角像素中心(0,0) |

4连通的C=1+ceil(HW/2)，8连通的C=1+ceil(H/2)ceil(W/2)。输出必须按完整C分配；仅前K行有效，其余行清零。固定输出容量避免Host读取像素内容或设备端K后再分配。

背景统计聚合全部零像素，不要求背景自身连通。全零图K=1；全前景K=2，背景stats=[-1,INT32_MAX,0,0,0]，centroids=[NaN,NaN]。空输入、非法属性、超范围尺寸和错误输出容量拒绝。无batch、FP16输入或950支持。

同版本、同设备的标签重复运行确定；不承诺OpenCV SAUF的行优先编号或跨版本编号相同。验收采用前景标签一一映射，并以同一映射比较统计。标签、数量、面积及bbox完全相等；质心有限元素逐一满足abs(error)≤1e-4+1e-6*abs(reference)，NaN单独检查。OpenCV的double质心是语义参考，本接口明确返回FP32。

## 构建与调用

在仓库根使用既有CANN环境：

```bash
bash build.sh --pkg --experimental --ops=connected_components_with_stats --soc=ascend910b --vendor_name=ccstats -j8
bash build_out/cann-ops-cv-ccstats-linux.aarch64.run --install-path=/absolute/private/install
export ASCEND_CUSTOM_OPP_PATH=/absolute/private/install/vendors/ccstats_cv
export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH
```

ACLNN头文件和库由上述构建生成。参见[接口](docs/aclnnConnectedComponentsWithStats.md)、[算法与资源](docs/design.md)、[示例](examples/test_aclnn_connected_components_with_stats.cpp)和[测试说明](tests/README.md)。通过`ASCEND_RT_VISIBLE_DEVICES`选择一张物理设备，运行前确认设备健康、空闲且已授权。示例校验物理设备与逻辑设备0的双向映射，并使用逻辑设备0执行。同一组性能比较使用同一张物理设备。


验证明细见[验证记录](docs/validation.md)，实测性能与限制见[性能记录](docs/performance.md)。当前优化实现结合4连通单行游程、8连通两行OR区间和动态二维分块，并提供经过完整输入证明的均匀／孤立路径及一维分核。各路径共享同一语义、容量和精度约定；最终demo5已通过Host41、CPU kernel572、比较器8项及30套真实kernel回归；性能报告保留完整矩阵、外部OpenCV对照和慢例。
