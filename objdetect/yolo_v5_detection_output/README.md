# YoloV5DetectionOutput

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：YOLOv5检测输出后处理。对3个尺度的锚框预测执行解码（含letterbox反映射与$(2\sigma)^{\alpha}$尺度变换），将目标置信度与类别分数合成为检测得分并做双阈值筛选，经稳定排序后逐类别执行贪心非极大值抑制（NMS），最终按跨类别累计上限输出TopK检测框及每图有效框数。
- kernel实现形态：PyPTO-Pro DSL（`op_kernel/yolo_v5_detection_output.py`，`@pl.jit`入口），由构建系统`enable_pypto_kernel`交付；host tiling为AscendC C++（`op_host/arch35/`）。
- 计算公式：

锚框解码（letterbox反映射；$\sigma$为各输入通道上已完成的Sigmoid值，$c$/$r$为单元列/行网格索引，$b_w$/$b_h$为锚框先验宽高）：

$$
x = \frac{(2\sigma_{tx} - 0.5) + c}{w_i} \cdot s_x + b_x, \quad
y = \frac{(2\sigma_{ty} - 0.5) + r}{h_i} \cdot s_y + b_y
$$

$$
w = \frac{(2\sigma_{tw})^{\alpha} \cdot b_w}{net_w} \cdot s_x, \quad
h = \frac{(2\sigma_{th})^{\alpha} \cdot b_h}{net_h} \cdot s_y
$$

其中letterbox反映射参数（$resize\_origin\_img\_to\_net=false$时按长边等比缩放；$true$时$s_x=s_y=1$、$b_x=b_y=0$）：

$$
s_x = \frac{net_w}{new_w}, \quad b_x = \frac{1 - s_x}{2}, \quad
s_y = \frac{net_h}{new_h}, \quad b_y = \frac{1 - s_y}{2}
$$

角点映射到原图像素域并做单侧裁剪（$x_1$/$y_1$下限0，$x_2$/$y_2$上限$img-1$）：

$$
x_1^p = \max((x - \tfrac{w}{2}) \cdot img_w, \ 0), \quad
x_2^p = \min((x + \tfrac{w}{2}) \cdot img_w, \ img_w - 1)
$$

（$y_1^p$/$y_2^p$同理，使用$h$与$img_h$。）

得分合成（$\sigma_o$为目标置信度，$\sigma_c$为类别分数）：

$$
score = \begin{cases} \sigma_o \cdot \sigma_c, & \sigma_o > obj\_threshold \\ 0, & \text{否则} \end{cases}
$$

类内NMS前对候选框做无条件坐标交换（$x_1/x_2$、$y_1/y_2$各取$\min/\max$，对齐TBE `exchange_coordinate`语义）：单侧裁剪产生的退化框（$x_1^p > x_2^p$）被修复后正常参与抑制，输出坐标为交换后的值。

NMS抑制条件（候选$t$与已保留框$q$，IoU严格大于阈值时抑制；交换后仍可能退化零面积（$x_1 = x_2$），$IoU=0/0=NaN$按不抑制处理）：

$$
IoU(t, q) = \frac{Area(t \cap q)}{Area(t) + Area(q) - Area(t \cap q)} > iou\_threshold \Rightarrow \text{抑制}
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>动态输入</td>
      <td>N=3K+1（默认N=10，K=3）张量列表：coord_data×3 (batch, boxes*4, h_i*w_i) + obj_prob×3 (batch, boxes, h_i, w_i) + classes_prob×3 (batch, classes, h_i, w_i) + img_info (batch, 4)。img_info每行为[net_h, net_w, img_h, img_w]。网格索引windex/hindex非输入，由算子内部生成。</td>
      <td>FLOAT16 / FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>box_out</td>
      <td>输出</td>
      <td>检测框输出(batch, 6, post_nms_topn)（out_box_dim=2时为(batch, 6*post_nms_topn)平铺视图）。平面0..5依次为x1p, y1p, x2p, y2p, score, label（label为类别索引浮点存储）。每batch仅前box_out_num[b]个位置有效。</td>
      <td>FLOAT16 / FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>box_out_num</td>
      <td>输出</td>
      <td>每图有效框数(batch, 8)，仅[b,0]有效，第2维8为32字节对齐保留。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>biases</td>
      <td>必选属性</td>
      <td>锚框先验(w,h)对，长度2*boxes*K，尺度i取段[2*boxes*i, 2*boxes*(i+1))，槽内(bw,bh)交错。元素须大于0。</td>
      <td>LIST_FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>boxes</td>
      <td>属性</td>
      <td>每尺度锚框数，默认3。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>coords</td>
      <td>属性</td>
      <td>坐标数，必须为4，默认4。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>classes</td>
      <td>属性</td>
      <td>类别数，默认80。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>relative</td>
      <td>属性</td>
      <td>是否输出相对坐标，默认true；false时解码结果乘原图宽高。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>obj_threshold</td>
      <td>属性</td>
      <td>目标置信度阈值，σo严格大于该值才保留候选，默认0.5。</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>post_nms_topn</td>
      <td>属性</td>
      <td>NMS后每图输出框数上限（跨类别累计），默认512。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>score_threshold</td>
      <td>属性</td>
      <td>类别分数阈值，得分严格大于该值才参与排序，默认0.5。</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>iou_threshold</td>
      <td>属性</td>
      <td>IoU抑制阈值，IoU严格大于该值时抑制，默认0.45。</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pre_nms_topn</td>
      <td>属性</td>
      <td>每类参与NMS的候选框数上限，默认512。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>N</td>
      <td>属性</td>
      <td>动态输入张量总数N=3K+1，默认10。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>resize_origin_img_to_net</td>
      <td>属性</td>
      <td>true表示原图直接缩放至网络输入尺寸（s=1、b=0），false表示letterbox等比缩放，默认false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out_box_dim</td>
      <td>属性</td>
      <td>box_out维度形态：3为(batch, 6, post_nms_topn)，2为(batch, 6*post_nms_topn)平铺，默认3。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>属性</td>
      <td>锚框宽高缩放指数(2σ)^α，默认2.0。</td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

1. 仅支持<term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>（arch35）；输入x全部张量为FLOAT16或FLOAT32（须同dtype，输出box_out跟随输入dtype）、ND，batch在组内一致，coord通道数==boxes*4，cls通道数==classes。
2. 尺度数K=3（动态输入张量总数N=10）；其余N当前报错不支持。
3. coords必须为4；boxes ∈ [1, 4]（偏置槽域2·boxes·K ≤ 24）。
4. 各尺度特征图h_i*w_i ∈ [16, 8192]。
5. classes ∈ [1, 80]。
6. biases长度= 2*boxes*K ≤ 24且元素均> 0。
7. pre_nms_topn、post_nms_topn ∈ [1, 1024]。
8. obj_threshold、score_threshold、iou_threshold ∈ [0, 1]；alpha > 0。
9. batch=0时算子早退（输出全零、有效框数为0）。
9a.坐标交换语义：NMS前对候选框x1/x2、y1/y2做(min,max)交换修复退化框后参与抑制，输出为交换后坐标；因此保留框坐标满足x1p ≤ x2p、y1p ≤ y2p，但可越出单侧裁剪界（如x2p > img_w−1或x1p < 0——下/上界各由对侧裁剪保证）。
10. 类短路：类别最大得分< 0.01时该类不进入NMS。
11. 构建要求：pypto_pro需提供`pl.dynamic_input_ptr`与`pl.simt`（`@pl.vector_function(mode="simt", ...)`）。CANN 9.3.0随包的pypto 0.2.1已支持SIMT但缺少动态输入访问，需更新的pypto_pro；CANN 9.2.0-beta.2等更早工具链则两者都不具备。不满足时CMake配置阶段会跳过本算子的编译（兼容性看护构建），9.3.0及以上且pypto_pro具备上述能力时正常编译。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| GE图模式 | [test_geir_yolo_v5_detection_output](examples/arch35/test_geir_yolo_v5_detection_output.cpp) | 通过[算子IR](op_graph/yolo_v5_detection_output_proto.h)构图方式调用YoloV5DetectionOutput算子。 |
