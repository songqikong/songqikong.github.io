---
layout: post
title: 新生暑期培训——第二周记录
tags: [study, deep learning]
---

## Part I：代码练习

> - MNIST 数据集分类：构建简单的 CNN 对 MNIST 数据集进行分类，并在实验中体会卷积与池化操作的作用。
> - CIFAR-10 数据集分类：使用 CNN 对 CIFAR-10 数据集进行分类。
> - 使用 VGG16 对 CIFAR-10 进行分类。

### 1.1 MNIST 数据集分类

<figure>
  <img src="/assets/img/posts/image-20230720162021713.png" alt="DataLoader 代码" loading="lazy">
  <figcaption>图 1-1：使用 DataLoader 加载 MNIST 数据集</figcaption>
</figure>

`DataLoader` 用于按批次加载数据集样本，创建时通常需要指定数据集对象、预处理 `transform`、`batch_size` 以及是否开启 `shuffle` 随机打乱。PyTorch 内置了许多常用数据集（可通过 `torchvision.datasets` 直接获取）；如果是自定义数据集，则需要继承 `Dataset` 类，并重写 `__len__` 与 `__getitem__` 方法以读取图像和对应标签。

<figure>
  <img src="/assets/img/posts/image-20230720162528080.png" alt="全连接神经网络与 CNN 在 MNIST 上的对比" loading="lazy">
  <figcaption>图 1-2：全连接神经网络与 CNN 的 Loss 和 Accuracy 对比</figcaption>
</figure>

通过对比全连接神经网络和 CNN 的实验结果可以发现，CNN 在 Loss 和 Accuracy 上都明显优于全连接网络，体现出更强的泛化能力。

<figure>
  <img src="/assets/img/posts/image-20230720162915230.png" alt="打乱像素后全连接神经网络与 CNN 的对比" loading="lazy">
  <figcaption>图 1-3：将样本像素打乱后的模型准确率对比</figcaption>
</figure>

当把图像像素顺序随机打乱后，CNN 的准确率大幅下降，甚至不如全连接网络。这说明 CNN 之所以泛化能力强，正是因为卷积核能够利用图像中**相邻像素的空间局部相关性**。

这也让我联想到 RNN：RNN 擅长捕捉输入序列前后元素之间的**时间顺序关系**。如果把 CNN 与 RNN 结合起来，岂不是既能提取空间特征，又能建模时间依赖，用来处理视频序列信息？

### 1.2 CIFAR-10 数据集分类

CIFAR-10 与 MNIST 不同，它是三通道彩色图像，且每个类别包含的纹理和背景变化丰富得多。最直观的感受是在 Colab 上用 T4 跑起来明显慢了不少（以前还能免费用到 V100，现在只剩 T4 了）。

<figure>
  <img src="/assets/img/posts/image-20230720164749679.png" alt="魔改版 LeNet 在 CIFAR-10 上的准确率" loading="lazy">
  <figcaption>图 1-4：魔改版 LeNet 在 CIFAR-10 上的测试准确率</figcaption>
</figure>

可以看到这个较浅的网络在 CIFAR-10 上的准确率并不高。原练习代码只训练了 10 个 epoch，我尝试将其改为 50 个 epoch 重新训练，但最终准确率并没有显著提升，说明瓶颈主要在于模型容量与结构本身，而不只是训练轮数不够。

<figure>
  <img src="/assets/img/posts/image-20230720170717636.png" alt="训练 50 轮结果" loading="lazy">
  <figcaption>图 1-5：将训练轮数增至 50 轮后的结果</figcaption>
</figure>

---

## Part II：问题总结

> 1. `DataLoader` 里面 `shuffle` 取不同值有什么区别？
> 2. `transform` 里取不同值有什么区别？
> 3. `epoch` 和 `batch` 的区别是什么？
> 4. `1×1` 卷积和全连接层（FC）有什么区别？主要起什么作用？
> 5. Residual Learning 为什么能够提升准确率？
> 6. 代码练习二里的网络和 1989 年 LeCun 提出的 LeNet 有什么区别？
> 7. 卷积以后 feature map 尺寸会变小，如何应用 Residual Learning？
> 8. 有什么方法可以进一步提升准确率？

### 2.1 Shuffle 的作用

`DataLoader` 中的 `shuffle` 参数控制每个 epoch 读取样本时是否打乱顺序：`True` 表示随机打乱读取，`False` 表示按原始顺序读取。

`shuffle` 的主要作用是避免模型学习到数据排列顺序本身带来的伪模式，防止每个 epoch 中每个 batch 的样本组合固定不变而导致优化陷入较差的局部最优或产生过拟合。正如常见解释所说：*"Shuffling helps break this order and ensures that the model doesn't learn any unintended sequence patterns from the data."*

### 2.2 Transform 的作用

`transform` 用于在加载数据时对图像进行预处理与变换（如旋转、裁剪、翻转、调整亮度或对比度等）。除了统一输入尺寸与格式外，`transform` 还有一个非常关键的作用——**数据增强（Data Augmentation）**。

当训练集样本量较小时，通过 `RandomCrop`、`RandomHorizontalFlip` 等随机变换，每个 epoch 模型看到的同一张原始图像都会以略微不同的形态出现，相当于在训练过程中动态扩充了数据多样性，从而有效抑制过拟合、提升模型泛化能力。

> **遗留思考**：`transform.Normalize` 在其中具体起什么作用？（提示：将像素分布标准化到零均值、单位方差附近，有助于梯度稳定与更快收敛。）

### 2.3 Epoch 和 Batch 的区别

- **Epoch**：指将整个训练集中的所有样本完整训练一遍的过程。
- **Batch（Batch Size）**：指在一个 epoch 内，每次前向/反向传播更新参数时从数据集中读取的样本数量。

### 2.4 1×1 卷积与全连接层（FC）

从数学形式上看，`1×1` 卷积在特定条件下等价于全连接层（FC）。

全连接层的输入通常需要展平为一维向量（等价于空间尺寸为 `1 × 1 × C` 的特征图），例如将 `1 × 1 × 4096` 的特征映射到 `1 × 1 × 84`。如果输入特征图的空间分辨率本身就是 `1 × 1`，那么 `1×1` 卷积和全连接层在计算上没有本质区别。

<figure>
  <img src="/assets/img/posts/image-20230720141352552.png" alt="LeNet 中的全连接层" loading="lazy">
  <figcaption>图 2-1：LeNet 中的全连接层</figcaption>
</figure>

但当输入特征图的空间尺寸大于 `1 × 1`（例如 `H × W × C`）时，`1×1` 卷积的优势就体现出来了：它在每个空间位置上独立执行跨通道线性组合，无需展平空间维度，也无需改变高和宽，常用来实现**跨通道信息交互与通道降维/升维**（减少计算量）。

<figure>
  <img src="/assets/img/posts/image-20230720142340042.png" alt="1×1 卷积的降维作用" loading="lazy">
  <figcaption>图 2-2：1×1 卷积的通道降维示意</figcaption>
</figure>

### 2.5 Residual Learning 为什么能够提升准确率？

Residual（残差）是 ResNet 提出的核心思想：通过引入跨层跳跃连接（shortcut connection），让网络块学习输入与目标输出之间的残差映射 $\mathcal{F}(x) = \mathcal{H}(x) - x$，并将输入 $x$ 直接叠加到输出上。

随着网络层数加深，直接堆叠卷积层很容易出现网络退化（degradation）与梯度传播困难。引入残差连接后，一方面为反向传播提供了梯度直通的“高速公路”，有效缓解了梯度消失；另一方面保留了浅层的低级特征，使极深网络也更容易优化，从而显著提升了模型表现。

<figure>
  <img src="/assets/img/posts/image-20230720144051218.png" alt="残差网络结构节选" loading="lazy">
  <figcaption>图 2-3：残差网络结构节选</figcaption>
</figure>

### 2.6 代码练习二的网络和 LeNet 有什么区别？

先对比两个网络的定义代码：

```python
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
```

```python
class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 6, 5),  # in_channels, out_channels, kernel_size
            nn.Sigmoid(),
            nn.AvgPool2d(2, 2),  # kernel_size, stride
            nn.Conv2d(6, 16, 5),
            nn.Sigmoid(),
            nn.AvgPool2d(2, 2)
        )
        self.fc = nn.Sequential(
            nn.Linear(16 * 4 * 4, 120),
            nn.Sigmoid(),
            nn.Linear(120, 84),
            nn.Sigmoid(),
            nn.Linear(84, 10)
        )

    def forward(self, img):
        feature = self.conv(img)
        output = self.fc(feature.view(img.shape[0], -1))
        return output
```

主要区别有三点：

1. **输入通道与尺寸不同**：练习二面向 CIFAR-10（3 通道 32×32），而经典 LeNet 面向 MNIST（1 通道 28×28）。
2. **池化方式不同**：LeNet 使用平均池化（Average Pooling），练习二的网络使用最大池化（Max Pooling）。
3. **激活函数不同**：LeNet 使用 Sigmoid，练习二的网络使用 ReLU。

### 2.7 ResNet 中特征图尺寸不同时如何相加？

这个问题在 ResNet 原论文中有明确解答：

> The identity shortcuts (Eqn.(1)) can be directly used when the input and output are of the same dimensions (solid line shortcuts in Fig. 3). When the dimensions increase (dotted line shortcuts in Fig. 3), we consider two options: (A) The shortcut still performs identity mapping, with extra zero entries padded for increasing dimensions. This option introduces no extra parameter; (B) The projection shortcut in Eqn.(2) is used to match dimensions (done by 1×1 convolutions). For both options, when the shortcuts go across feature maps of two sizes, they are performed with a stride of 2.
>
> —— *Deep Residual Learning for Image Recognition*

简言之，可以通过在恒等分支上使用步长为 2 的 `1×1` 卷积做线性投影（或下采样配合零填充）来对齐空间分辨率与通道数，然后再相加。

### 2.8 进一步提升准确率的方法

提升测试集准确率本质上围绕**增强模型表达能力**与**抑制过拟合（提升泛化能力）**两条路径展开：

**增强模型拟合与数据质量：**

1. 提升数据集质量与多样性，例如数据清洗、补充样本以及针对性的数据增强。
2. 选用表达能力更强的网络架构（如更深的残差网络、现代卷积或注意力主干），配合合理的预训练权重。

**抑制过拟合（正则化与训练策略）：**

1. 引入归一化层（如 Batch Normalization、Layer Normalization）与权重衰减（Weight Decay）。
2. 合理使用 Pooling、Dropout 等结构减少冗余参数与协同适应。
3. 配合学习率衰减策略（如 Cosine Annealing、StepLR）进行精细收敛。
4. 使用早停（Early Stopping），基于验证集表现及时终止训练。
