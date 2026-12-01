# aclnnConnectedComponentsWithStats

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term> | × |
| <term>Atlas A3训练系列产品/Atlas A3推理系列产品</term> | √ |
| <term>Atlas A2训练系列产品/Atlas A2推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 接口说明

```cpp
aclnnStatus aclnnConnectedComponentsWithStatsGetWorkspaceSize(
    const aclTensor* image, int64_t connectivity,
    const aclTensor* numLabels, const aclTensor* labels,
    const aclTensor* stats, const aclTensor* centroids,
    uint64_t* workspaceSize, aclOpExecutor** executor);
aclnnStatus aclnnConnectedComponentsWithStats(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

类型、形状、容量和边界语义见上级README。所有tensor使用设备内存、ND、连续存储。输出内存互不重叠且不得与输入或workspace别名。K存放在numLabels[0]；执行异步，读取输出前必须同步相应stream。GetWorkspaceSize不读取输入像素；调用者分配返回的完整workspace并维持到stream完成。每次查询返回的executor按CANN ACLNN执行接口使用。

参数不满足类型、维度、连通性、容量、尺寸或UB约束时查询/tiling返回非成功状态。不要依赖特定错误数值；检查两个API和同步接口的返回码。未知-1维度仅用于图编译推导，运行时必须解析到正整数。

容量上界由像素图最大独立集给出，包含预留背景槽。无可变容量属性，因此不存在静默截断、部分输出或越容量回退行为。输出有效行与labels的编号一致。
