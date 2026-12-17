# CropAndResize

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：从输入图像中提取多个裁剪区域，并将它们统一调整为指定大小，支持双线性插值和最近邻插值。
- 计算公式：

  输入x的shape为(batch, image_height, image_width, depth)。对于第$i$个框（$i \in [0, num\_boxes)$），令$b = box\_index[i]$，$(y_1, x_1, y_2, x_2) = boxes[i]$。裁剪后图像的高和宽由crop_size指定，分别为crop_height和crop_width。输出$y$在位置$(i, p_y, p_x, d)$的值按以下公式计算。

  - method = bilinear时：

    1. 计算缩放比例$height\_scale$和$width\_scale$：

       $$
       height\_scale = \begin{cases} (y_2 - y_1) \times (image\_height - 1) / (crop\_height - 1), & crop\_height > 1 \\ 0, & crop\_height = 1 \end{cases}
       $$

       $$
       width\_scale = \begin{cases} (x_2 - x_1) \times (image\_width - 1) / (crop\_width - 1), & crop\_width > 1 \\ 0, & crop\_width = 1 \end{cases}
       $$

    2. 将输出坐标$(p_y, p_x)$映射到输入图像坐标$(in\_y, in\_x)$：

       $$
       in\_y = \begin{cases} y_1 \times (image\_height - 1) + p_y \times height\_scale, & crop\_height > 1 \\ 0.5 \times (y_1 + y_2) \times (image\_height - 1), &     crop\_height = 1 \end{cases}
       $$

       $$
       in\_x = \begin{cases} x_1 \times (image\_width - 1) + p_x \times width\_scale, & crop\_width > 1 \\ 0.5 \times (x_1 + x_2) \times (image\_width - 1), & crop\_width =     1 \end{cases}
       $$

       若$in\_y < 0$或$in\_y > image\_height - 1$或$in\_x < 0$或$in\_x > image\_width - 1$，则：

       $$
       y(i, p_y, p_x, d) = extrapolation\_value
       $$

       否则，进行双线性插值。令$top = \lfloor in\_y \rfloor$，$bottom = \lceil in\_y \rceil$，$left = \lfloor in\_x \rfloor$，$right = \lceil in\_x \rceil$，$y\_ratio = in\_y - top$，$x\_ratio = in\_x - left$，则：

       $$
       \begin{aligned}
       y(i, p_y, p_x, d) =\; & (1 - y\_ratio)(1 - x\_ratio) \cdot x(b, top, left, d) \\
       +\; & (1 - y\_ratio) \cdot x\_ratio \cdot x(b, top, right, d) \\
       +\; & y\_ratio \cdot (1 - x\_ratio) \cdot x(b, bottom, left, d) \\
       +\; & y\_ratio \cdot x\_ratio \cdot x(b, bottom, right, d)
       \end{aligned}
       $$

  - method = nearest时：

    $height\_scale$、$width\_scale$、$in\_y$、$in\_x$的计算方式与bilinear方法相同。

    若$in\_y$或$in\_x$越界（条件同bilinear），则：

    $$
    y(i, p_y, p_x, d) = extrapolation\_value
    $$

    否则，取最近邻像素：

    $$
    y(i, p_y, p_x, d) = x(b, round(in\_y), round(in\_x), d)
    $$

    其中$round(\cdot)$为四舍五入取整。

  - method = bilinear_v2时：

    1. 首先将归一化框坐标映射为输入图像上的像素坐标，计算裁剪窗口。令$map(c, n) = \lfloor c \times n \rfloor$（当$c = 1$时取$n - 1$），$y_{1o} = map(y_1, image\_height)$，$x_{1o} = map(x_1, image\_width)$，$y_{2o} = map(y_2, image\_height)$，$x_{2o} = map(x_2, image\_width)$，则裁剪窗口的高$h$和宽$w$为：

       $$
       h = |y_{2o} - y_{1o}| + 1, \quad w = |x_{2o} - x_{1o}| + 1
       $$

       令$s_y=1$（$y_{2o} \ge y_{1o}$时），否则$s_y=-1$；宽度方向同理定义$s_x$。采样沿端点顺序进行，反向框在对应轴上翻转。

    2. 对于输出位置$(p_y, p_x)$，计算其在裁剪窗口中的浮点索引$r_y$和$r_x$：

       $$
       r_y = (p_y + 0.5) \times h / crop\_height - 0.5
       $$

       $$
       r_x = (p_x + 0.5) \times w / crop\_width - 0.5
       $$

    3. 计算插值下标和权重。令$clamp(v, lo, hi) = \max(\min(v, hi), lo)$，则：

       $$
       lower\_y = clamp(\lfloor r_y \rfloor, 0, h - 1), \quad upper\_y = clamp(\lceil r_y \rceil, 0, h - 1)
       $$

       $$
       lower\_x = clamp(\lfloor r_x \rfloor, 0, w - 1), \quad upper\_x = clamp(\lceil r_x \rceil, 0, w - 1)
       $$

       $$
       y\_ratio = r_y - lower\_y, \quad x\_ratio = r_x - lower\_x
       $$

    4. 检查全局图像坐标：将窗口内的相对下标乘以对应方向$s_y$、$s_x$并加到窗口起点后，若任一采样下标超出图像范围，则当前输出的所有通道均使用`extrapolation_value`，不读取越界像素。当框坐标超出`[0, 1]`时，还需检查沿采样方向计算的浮点图像坐标，超出图像边界同样外插；框坐标在`[0, 1]`内时，窗口边缘按上述公式钳制。否则进行双线性插值：

       $$
       \begin{aligned}
       y(i, p_y, p_x, d) =\; & (1 - y\_ratio)(1 - x\_ratio) \cdot x(b, y_{1o} + s_y \cdot lower\_y, x_{1o} + s_x \cdot lower\_x, d) \\
       +\; & (1 - y\_ratio) \cdot x\_ratio \cdot x(b, y_{1o} + s_y \cdot lower\_y, x_{1o} + s_x \cdot upper\_x, d) \\
       +\; & y\_ratio \cdot (1 - x\_ratio) \cdot x(b, y_{1o} + s_y \cdot upper\_y, x_{1o} + s_x \cdot lower\_x, d) \\
       +\; & y\_ratio \cdot x\_ratio \cdot x(b, y_{1o} + s_y \cdot upper\_y, x_{1o} + s_x \cdot upper\_x, d)
       \end{aligned}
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
      <td>输入</td>
      <td>输入为四维的Tensor，其shape为(batch, image_height, image_width, depth)，其中image_height和image_width必须是正数。对应计算公式描述中的`输入x`。</td>
      <td>UINT8、UINT16、INT8、INT16、INT32、INT64、FLOAT16、FLOAT、DOUBLE</td>
      <td>NHWC</td>
    </tr>
    <tr>
      <td>boxes</td>
      <td>输入</td>
      <td>二维Tensor，其shape为(num_boxes, 4)。第i行指定了box_index[i]在图像中一个框的位置，并且使用归一化坐标[y1, x1, y2, x2]进行表示。bilinear/nearest将归一化y坐标通过y*(image_height - 1)映射到图像坐标；bilinear_v2按上述map公式计算窗口端点（精确坐标1映射到最后一个有效像素）。允许y1 > y2，在这种情况下，采样的裁剪区域会是原始图像的上下翻转版。宽度维度的处理方式相似，归一化坐标值超出[0, 1]范围时，使用extrapolation_value外插值进行补齐。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>box_index</td>
      <td>输入</td>
      <td>boxes的索引，其shape为(num_boxes)的一维tensor，取值范围[0, batch)，box_index[i]的值指定了第i个框所对应的图像。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>crop_size</td>
      <td>输入</td>
      <td>包含2个元素的1-D的Tensor，shape为(2,)，两个元素的值分别为crop_height和crop_width，所有裁剪后的图像区域都会被调整为此大小。图像内容的长宽比不会被保留。crop_height和crop_width必须是正数。对应计算公式描述中的`crop_size`。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>extrapolation_value</td>
      <td>可选属性</td>
      <td><ul><li>可选外插值。</li><li>默认值为0.0。</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>method</td>
      <td>可选属性</td>
      <td><ul><li>指定调整大小时的采样方法，为可选字符串。对应计算公式中的`method`。</li><li>提供的方法有：“bilinear”、“nearest”、“bilinear_v2”。</li><li>默认值为“bilinear”。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>返回一个四维Tensor，shape大小为(num_boxes, crop_height, crop_width, depth)。对应计算公式描述中的`输出y`。</td>
      <td>FLOAT、FLOAT16</td>
      <td>NHWC</td>
    </tr>
  </tbody></table>

## 约束说明

本算子提供**AiCore**与**AiCpu**两种实现。图模式下由GE引擎分配自动路由：输入满足AiCore约束时优先由AiCore执行；不满足AiCore约束时自动fallback到AiCpu执行。

**AiCore实现约束：**

- 数据类型：x支持FLOAT16、FLOAT、UINT8、UINT16、INT8、INT16、INT32、INT64；boxes支持FLOAT、FLOAT16（y数据类型与boxes一致）；box_index、crop_size为INT32。
- x为4维Tensor，数据格式支持ND、NHWC、NCHW；boxes为2维且第二维为4；box_index为1维，长度与boxes的第一维相同；crop_size为长度为2的一维Tensor。
- batch、image_height、image_width、depth、crop_height、crop_width都必须为正数，num_boxes不能为负数。
- method支持bilinear和nearest，bilinear_v2由AiCpu执行。
- 支持动态shape输入，运行时由tiling按实际shape校验。

**AiCpu实现能力：**

- 数据类型：x支持UINT8/INT8/UINT16/INT16/INT32/INT64/FLOAT16/FLOAT/DOUBLE；boxes仅支持FLOAT；y为FLOAT。
- method支持bilinear/nearest/bilinear_v2。

## 调用说明

| 调用方式 | 样例代码                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| 图模式调用 | [test_geir_crop_and_resize](./examples/test_geir_crop_and_resize.cpp)   | 通过[算子IR](./op_graph/crop_and_resize_proto.h)构图方式调用CropAndResize算子。 |
