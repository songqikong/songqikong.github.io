---
layout: post
title: A Brief Study Note of "SCoDA"
archived: true
tags: [paper reading, deep learning, point cloud completion]
---

> **Paper:** *SCoDA: Domain Adaptive Shape Completion for Real Scans* (CVPR 2023)

## I. Abstract

> 3D shape completion from point clouds is a challenging task, especially from scans of real-world objects. Considering the paucity of 3D shape ground truths for real scans, existing works mainly focus on benchmarking this task on synthetic data, e.g. 3D computer-aided design models. However, the domain gap between synthetic and real data limits the generalizability of these methods. Thus, we propose a new task, SCoDA, for the domain adaptation of real scan shape completion from synthetic data. A new dataset, ScanSalon, is contributed with a bunch of elaborate 3D models created by skillful artists according to scans. To address this new task, we propose a novel cross-domain feature fusion method for knowledge transfer and a novel volume-consistent self-training framework for robust learning from real data. Extensive experiments prove our method is effective to bring an improvement of 6%–7% mIoU.

从真实世界扫描点云中进行三维形状补全是一项极具挑战性的任务。由于真实扫描数据普遍缺乏对应的完整三维真值（Ground Truth），已有工作大多只在合成数据（如 CAD 模型模拟扫描得到的点云）上进行训练与测试；然而合成域与真实扫描域之间存在显著的域差异（Domain Gap），限制了模型在真实场景中的泛化能力。

为此，本文提出了一个新任务 **SCoDA**（Domain Adaptive Shape Completion，面向真实扫描的域自适应形状补全），同时贡献了包含 800 个由建模师依据真实扫描手工构建精细 3D 模型的数据集 **ScanSalon**，并提出了**跨域特征融合模块（CDFF）**与**体积一致自训练框架（VCST）**来分别实现跨领域知识迁移和真实域鲁棒特征学习。

<figure>
  <img src="/assets/img/posts/image-20230927184404751.png" alt="SCoDA task and ScanSalon dataset overview" loading="lazy">
  <figcaption>Figure 1: SCoDA 任务旨在将合成域的知识迁移至含噪且残缺的真实扫描补全中，并配套构建了包含真实扫描与精细 3D 模型配对的数据集 ScanSalon。</figcaption>
</figure>

---

## II. Contributions

- **提出新任务与数据集**：定义了面向真实扫描的域自适应三维形状补全任务 **SCoDA**，并构建了涵盖 6 类常见物体的 **ScanSalon** 数据集（含 800 个精细制作的三维真值模型）。
- **设计跨域特征融合模块（CDFF）**：基于“同一类别的全局拓扑结构在合成域与真实域之间具有共性（域不变），而局部噪声、稀疏和残缺模式具有域特异性”的观察，将合成域的全局结构知识与真实域的局部特征自适应融合。

  > For an effective transfer, we observe that although the local patterns of real scans (e.g., noise, sparsity, and incompleteness) are distinct from the simulated synthetic ones, the global topology or structure in a same category is usually similar between the synthetic and real data... In other words, the global topology is more likely to be domain invariant, while the local patterns are more likely to be domain specific.

- **提出体积一致自训练框架（VCST）**：通过构造不同不完整程度的增强视图并约束其隐式占用预测一致性，提升模型对真实扫描复杂遮挡与残缺模式的鲁棒性。
- **建立评估基准**：在 ScanSalon 上为 SCoDA 任务构建了多种域自适应基线评估，充分验证了所提方法的有效性（mIoU 提升 6%–7%）。

---

## III. Method

本文以隐式重建网络 **IF-Nets** 为基础框架：一方面通过 **CDFF** 将标注丰富的合成域中的全局物体形状知识迁移到真实域；另一方面通过 **VCST** 充分挖掘无标注真实扫描数据中的域内局部结构信息。

### 3.1 Implicit Feature Networks (IF-Nets)

IF-Nets 由用于多尺度特征提取的 3D CNN 编码器 $g(\cdot)$ 和用于隐式占用解码的多层感知机 $f(\cdot)$ 组成。

给定输入点云 $P$，首先将其离散化为体素表示 $\mathbf{X} \in \mathbb{R}^{N \times N \times N}$（$N$ 为输入分辨率），随后送入 $L$ 层三维编码器 $g(\cdot)$ 生成多尺度特征：

$$
\{\mathbf{F}_1, \dots, \mathbf{F}_L\}
$$

接着将各尺度特征上采样至相同空间分辨率并沿通道维度拼接：

$$
\mathbf{F} = \mathrm{concat}\big(\{\mathrm{upsample}(\mathbf{F}_1), \dots, \mathrm{upsample}(\mathbf{F}_L)\}\big)
$$

$$
g(\mathbf{X}) = \mathbf{F}, \quad \mathbf{X} \in \mathbb{R}^{N \times N \times N}, \quad \mathbf{F} \in \mathbb{R}^{d \times N \times N \times N}
$$

其中 $d$ 为所有尺度特征通道数之和，$\mathbf{F}$ 与输入体素空间 $\mathbf{X}$ 保持空间对齐。对于任意连续查询点 $\mathbf{p} \in \mathbb{R}^3$，可通过三线性插值从 $\mathbf{F}$ 中提取特征 $\mathbf{F}(\mathbf{p})$，并输入逐点解码器 $f(\cdot)$ 预测该点位于物体内部还是外部：

$$
f(\mathbf{F}, \mathbf{p}) = f(\mathbf{F}(\mathbf{p})) \mapsto \{0, 1\}
$$

给定由真值网格预计算得到的占用标签 $o(\mathbf{p}) \in \{0, 1\}$，使用二元交叉熵（BCE）损失联合训练 $g$ 和 $f$：

$$
\min L_{\mathrm{IF}} = \mathrm{BCE}\big(f(\mathbf{F}, \mathbf{p}),\, o(\mathbf{p})\big)
$$

### 3.2 Cross-Domain Feature Fusion (CDFF)

原始 IF-Net 依赖大量完整形状真值生成的占用标签来监督训练，而真实扫描数据往往没有配对的完整 3D 真值。基于“合成数据擅长提供类别通用的全局拓扑先验，而目标域真实数据更能反映本地扫描的局部模式”这一观察，作者设计了 **跨域特征融合模块（CDFF）**。

具体而言，分别使用源域编码器 $g\_s(\cdot)$ 和目标域编码器 $g\_t(\cdot)$ 提取多尺度体积特征 $\mathbf{F}\_s$ 与 $\mathbf{F}\_t$，并通过通道权重向量 $\mathbf{w} \in [0, 1]^d$ 进行线性融合：

$$
\mathbf{F} = \mathbf{w} \cdot \mathbf{F}_s + (1 - \mathbf{w}) \cdot \mathbf{F}_t
$$

权重 $\mathbf{w}$ 的设计兼顾两项原则：1）深层特征更偏重源域全局信息，浅层特征更保留目标域局部细节；2）允许自适应学习以保持灵活性。其计算方式为：

$$
\mathbf{w} = \alpha \cdot h(\mathbf{F}_s \odot \mathbf{F}_t) + \mathbf{w}^0
$$

其中 $\alpha \in \mathbb{R}^+$ 控制自适应调制幅度，$h(\cdot) \to [0, 1]^d$ 是以 Sigmoid 结尾的两层 MLP，$\odot$ 表示逐元素乘积后在空间维度上进行全局池化（输出 $d$ 维向量）。常数先验向量 $\mathbf{w}^0 \in [0, 1]^d$ 按特征所属层深线性设定：

$$
w_i^0 = \frac{l_i}{L + 1}, \quad i \in \{1, 2, \dots, d\}
$$

其中 $l\_i \in \{1, 2, \dots, L\}$ 表示第 $i$ 个通道来自编码器的第几层。这样，通道越深（越偏向全局语义），$w\_i^0$ 越大，融合特征就越依赖源域全局特征 $\mathbf{F}\_s$；反之浅层通道更多保留目标域局部特征 $\mathbf{F}\_t$。最后对 $\mathbf{w}$ 做裁剪以限制在 $[0, 1]$ 区间内。

### 3.3 Volume-Consistent Self-Training (VCST)

在目标域缺少完整真值监督的情况下，作者提出**体积一致自训练（VCST）**：为同一真实扫描构造两种残缺程度不同的增强视图，并强制模型对二者产生一致的隐式占用预测，从而促使模型学会从更残缺的观测中“补全”出完整几何。

<figure>
  <img src="/assets/img/posts/image-20230927182604041.png" alt="Overview of SCoDA architecture" loading="lazy">
  <figcaption>Figure 2: SCoDA 整体架构。源域与目标域分别拥有独立 IF-Net 编码器并共享隐式解码器；CDFF 自适应融合全局与局部特征，VCST 则通过对同一目标的不同残缺视图施加一致性约束学习局部细节。</figcaption>
</figure>

具体做法是：先用无监督聚类（如 k-means）按空间位置将点云粗略划分为 $K$ 个局部区域；再分别随机丢弃不同数量的簇并结合随机下采样，生成完整度一高一低的两个视图 $\mathbf{X}^A$ 与 $\mathbf{X}^B$（保留簇数 $K \ge K\_A > K\_B$）。相比随机遮挡体素块，基于表面聚类的增强策略更贴合真实物体的部件级残缺特性。

设两视图提取的特征为 $\mathbf{F}^A, \mathbf{F}^B$，则对同一查询点 $\mathbf{p}$ 的占用预测施加一致性约束：

$$
\min L_{\mathrm{CT}} = \mathrm{BCE}\big(f(\mathbf{F}^B, \mathbf{p}),\, f(\mathbf{F}^A, \mathbf{p})\big)
$$

该损失等价于将更完整视图 $\mathbf{X}^A$ 的预测作为较残缺视图 $\mathbf{X}^B$ 的伪标签。为防止目标域早期噪声预测误导训练，模型仅保留 $f(\mathbf{F}^A, \mathbf{p})$ 高置信度的查询点参与一致性监督。整体损失由有监督损失 $L\_{\mathrm{IF}}$ 与自训练一致性损失 $L\_{\mathrm{CT}}$ 相加构成。

---

## IV. Dataset (ScanSalon)

<figure>
  <img src="/assets/img/posts/image-20230927184531375.png" alt="Procedure of 3D model crafting in ScanSalon" loading="lazy">
  <figcaption>Figure 3: ScanSalon 人工 3D 模型制作流程：(i) 从场景点云提取单个物体扫描；(ii) 构建粗略网格拟合扫描；(iii) 补充精细几何细节；(iv) 根据质检员反馈修正瑕疵。</figcaption>
</figure>

### 4.1 Overview & Data Collection

- **规模与类别**：ScanSalon 共收集了 7,644 个真实扫描样本，其中 800 个物体配备了手工制作的精细 3D 形状真值，涵盖 5 类室内物体（椅子、桌子、沙发、床、灯）和 1 类室外物体（汽车）。
- **数据来源**：真实扫描提取自室内数据集 ScanNet 与室外数据集 KITTI，依据实例分割标注裁剪并对准到统一姿态与尺度，并与 ShapeNet 中的合成 CAD 模型库保持对齐。

<figure>
  <img src="/assets/img/posts/image-20230928163355688.png" alt="Statistics of ScanSalon dataset" loading="lazy">
  <figcaption>Table 1: ScanSalon 数据集统计信息</figcaption>
</figure>

### 4.2 Shape Annotation for Real Scans

两位专业三维建模师借助 Maya 软件，参考点云扫描及多视角真实照片手工构建高保真网格模型（平均每个模型耗时 0.5–1.0 小时，总耗时约 2.5 个月）；随后由 8 名质检员从“与照片真实外观的一致性”和“与扫描点云的几何贴合度”两个维度反复核验并迭代修正，确保人工真值的可靠度。

<figure>
  <img src="/assets/img/posts/image-20230928164508268.jpg" alt="ScanSalon data visualization" loading="lazy">
  <figcaption>Figure 4: ScanSalon 数据示例，每组依次为：原始扫描点云（左）、手工制作网格（中）、多视角照片参考（右）。</figcaption>
</figure>
