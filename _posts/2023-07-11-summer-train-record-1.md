---
layout: post
title: 新生暑期培训——第一周记录
tags: [study, deep learning]
---

## Part I：代码练习

> 在 Google Colab 上完成 PyTorch 代码练习中的「2.1 PyTorch 基础练习」与「2.2 螺旋数据分类」，记录关键步骤并整理思考与解读。

### 1.1 PyTorch 基础练习

在接触 PyTorch 之前，我只知道 NumPy 是 Python 里非常强大的数值处理工具，尤其是 `ndarray` 提供了丰富的数组操作函数。因此刚用上 PyTorch 时，我第一个好奇的问题是：既然已经有现成的 `ndarray`，为什么深度学习框架还要专门定义一个 `Tensor` 数据结构？

搜索之后，所有答案几乎都指向同一句话：**Tensor 可以在 GPU 上进行运算，而 NumPy 不行。** 那么问题又来了——**为什么呢？**

<figure>
  <img src="/assets/img/posts/image-20230711101813212.png" alt="NumPy 与 Tensor 分别实现转置数列" loading="lazy">
  <figcaption>图 1：Tensor 与 NumPy 分别实现转置数列</figcaption>
</figure>

**显卡与并行计算**

在过去几年的显卡挖矿浪潮中，我对 GPU 的基本特点有了直观认知：显卡擅长用成千上万个流处理器单元并行执行大量简单的算术与哈希运算。这能解释为什么我们需要用 GPU 来加速矩阵和张量运算，但还不能解释 PyTorch 究竟是如何把计算送到 GPU 上去的。

**CUDA 与 Tensor Core**

NVIDIA 显卡的 CUDA 工具套件是其在 AI 加速计算领域建立生态优势的核心。从 Volta 架构开始，NVIDIA 在显卡中引入了专用于矩阵乘加运算的 Tensor Core 单元，使深度学习算力相比上一代大幅提升，而 CUDA 及其底层库（如 cuBLAS、cuDNN）则是调用这些硬件算力的接口。

理清这一层关系后，原因就清晰了：**PyTorch 在 `Tensor` 底层封装了面向 CUDA 的运算实现，因此能够直接调度 GPU 完成并行计算。**

<figure>
  <img src="/assets/img/posts/image-20230711110106947.png" alt="在 PyTorch 中选择 GPU 或 CPU 进行运算" loading="lazy">
  <figcaption>图 2：在 PyTorch 中选择 GPU 或 CPU 进行运算</figcaption>
</figure>

### 1.2 螺旋数据分类

在生成螺旋数据部分，我认为最重要的是理解 `N`、`D`、`C`、`H` 在 `X` 和 `Y` 中的含义：

- `X` 为特征矩阵，为样本集中的每个样本确定一个特征向量。在二维平面中，每个点只有横纵坐标两个特征，因此每个样本的**特征维度就是 `x` 轴与 `y` 轴坐标**（即 `D = 2`）。
- `Y` 为样本标签，用来标记每个点所属的类别。

<figure>
  <img src="/assets/img/posts/image-20230711143812345.png" alt="螺旋数据特征矩阵 X" loading="lazy">
  <img src="/assets/img/posts/image-20230711143926295.png" alt="螺旋数据标签 Y" loading="lazy">
  <figcaption>图 3：X 与 Y 的 Tensor 形状与内容</figcaption>
</figure>

课程中给出了两个用 `nn.Sequential` 搭建的网络结构：第一个只包含线性层（输入层直接到输出层），第二个在两层线性变换之间加入了 ReLU 激活函数，结果模型的准确率大幅提升（从约 50% 提升至 95%）。这里值得思考的问题是：**为什么加入 ReLU 激活函数之后，网络的准确率会大幅提高？**

我之前的学习中也思考过这个问题：单纯的线性层堆叠本质上仍然是一个线性分类器，**无法解决非线性可分问题（例如经典的异或问题）**，因为其决策边界只能是直线或超平面，刻画不出螺旋线这样弯曲的二维分布。**激活函数的引入打破了线性叠加的局限，将线性特征映射到非线性空间中**，从而让网络能够拟合复杂的非线性决策边界。

<figure>
  <img src="/assets/img/posts/image-20230711150227278.png" alt="加入 ReLU 激活函数与未加 ReLU 函数的对比" loading="lazy">
  <figcaption>图 4：加入 ReLU 激活函数与未加 ReLU 函数的分类边界对比</figcaption>
</figure>

---

## Part II：问题总结

> 思考问题：
> 1. AlexNet 有哪些特点？为什么可以比 LeNet 取得更好的性能？
> 2. 激活函数有哪些作用？
> 3. 梯度消失现象是什么？
> 4. 神经网络是更宽好还是更深好？
> 5. 为什么要使用 Softmax？
> 6. SGD 和 Adam 哪个更有效？

### 2.1 AlexNet 与 LeNet

<figure>
  <img src="/assets/img/posts/v2-e9a257c28ac97f4a2f3015bba33da7e3_b.png" alt="AlexNet 网络结构" loading="lazy">
  <img src="/assets/img/posts/image-20230711153459013.png" alt="LeNet 网络结构" loading="lazy">
  <figcaption>图 5（上）：AlexNet 网络结构；图 6（下）：LeNet 网络结构</figcaption>
</figure>

要说 AlexNet 的特点，比较典型的几点包括：

1. **引入了局部响应归一化（LRN）与 Dropout**：在《[神经网络与深度学习](https://nndl.github.io/)》中提到，抑制过拟合、增强泛化能力的方法统称为正则化。

   > 局部响应归一化（LRN）对局部神经元的活动创建竞争机制，使得其中响应比较大的值变得相对更大，并抑制其他响应较小的神经元，增强了模型的泛化能力。

2. **更深的网络与更多参数**：相比 LeNet，AlexNet 堆叠了更多卷积层与更大规模的参数，具备更强的特征表征与拟合能力。
3. **池化方式与激活函数不同**：AlexNet 池化层使用 Max Pooling，而 LeNet 使用的是 Average Pooling；此外 AlexNet 用 ReLU 替代了 Sigmoid/Tanh，缓解了深层网络中的梯度消失问题并加快了收敛。

### 2.2 激活函数的作用

延续 1.2 节的思考：**激活函数为神经网络引入非线性因素**，使网络能够突破线性分类器的表达上限，逼近任意复杂的非线性函数。

<figure>
  <img src="/assets/img/posts/20210106110219329.png" alt="ReLU 激活函数" loading="lazy">
  <figcaption>图 7：ReLU 激活函数</figcaption>
</figure>

<figure>
  <img src="/assets/img/posts/image-20230711161158152.png" alt="Sigmoid 激活函数" loading="lazy">
  <figcaption>图 8：Sigmoid 激活函数及其导数</figcaption>
</figure>

### 2.3 什么是梯度消失现象？

说到梯度消失，就必须提到梯度下降与反向传播。梯度下降通过沿负梯度方向迭代更新参数来寻找目标函数的局部极小值，而梯度需要依赖反向传播中的链式求导法则逐层向前传递。

根据链式法则，反向传播的梯度是一连串偏导数的乘积。如果链条中某些环节的导数长期远小于 1，经过多层连乘之后，传到浅层的梯度就会迅速衰减甚至趋近于零。以 Sigmoid 激活函数（见图 8）为例，当输入落入绝对值较大的饱和区时，其导数非常接近 0，极易导致深层网络出现梯度消失。

### 2.4 神经网络是更宽好还是更深好？

大量实验与工程经验表明，在合理优化的前提下，**更深的网络通常比单纯加宽的网络表现更好**。

从特征表达的角度可以这样理解：浅层网络提取的是边缘、纹理等低级局部特征，而深层网络能够将这些低级特征逐层组合为更抽象的高级语义特征（例如：先组合出耳朵、胡须、圆脸，再判断这是一只猫）。如果网络只是很宽但很浅，它虽然能记住大量孤立的低级特征，却缺乏逐层组合结构关系的能力——只要输入凑齐了这些局部特征，它就可能误判为目标类别。

<figure>
  <img src="/assets/img/posts/image-20230711164540560.png" alt="浅层特征组合示意图" loading="lazy">
  <figcaption>图 9：对于宽而浅的模型，缺乏高层结构约束时，打乱局部特征的图形也可能被误判</figcaption>
</figure>

### 2.5 为什么要使用 Softmax？

在多分类任务中，网络最后一层输出的是各个类别对应的原始实数分数（logits），数值范围无界且不具备概率意义。Softmax 将这组分数指数归一化，转化为总和为 1 的概率分布，从而直观表示样本属于每个类别的概率，也方便与交叉熵损失函数配合优化。

### 2.6 SGD 和 Adam 哪个更有效？

从原理上看，Adam 结合了 Momentum 的一阶矩动量与 RMSProp / AdaGrad 的二阶矩自适应学习率，能够为不同参数动态调整步长，因此在训练初期往往收敛更快、对超参数也没那么敏感；而 SGD（尤其是配合 Momentum 和合适学习率调度）在不少视觉分类任务中往往能收敛到泛化性更好的极小值。

实际选择时并不存在绝对的“谁更好”，往往取决于具体任务与调参习惯：想快速验证想法时常先用 Adam/AdamW，追求极致泛化或遵循经典配方时也会选用 SGD。
