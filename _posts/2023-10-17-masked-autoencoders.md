---
layout: post
title: Masked Autoencoders Are Scalable Vision Learners
archived: true
tags: [paper reading, deep learning, vision, kaiming]
---

> **Paper:** *Masked Autoencoders Are Scalable Vision Learners* (CVPR 2022, Kaiming He et al.)

## 0. Background: Autoencoder

Autoencoder（自编码器）是一类经典的生成与表征学习框架，提供了 **Encoder-Decoder（编码器-解码器）** 的基本范式：

1. **Encoder（编码器）**：将原始高维输入（如图像）压缩映射为低维潜向量（Embedding / Latent Code）。
2. **Decoder（解码器）**：将压缩后的潜向量重构还原为原始输入空间，并通过最小化重构误差（Reconstruction Error）完成无监督联合训练。

其中，**去噪自编码器（Denoising Autoencoder, DAE）** 通过主动破坏输入信号（例如随机屏蔽像素或去掉颜色通道），迫使模型从受损输入中恢复出原始未损坏的信号，从而学习更鲁棒的表征。

---

## I. Abstract

> This paper shows that masked autoencoders (MAE) are scalable self-supervised learners for computer vision. Our MAE approach is simple: **we mask random patches of the input image and reconstruct the missing pixels**. It is based on two core designs. First, we develop an asymmetric encoder-decoder architecture, with an encoder that operates only on the visible subset of patches (without mask tokens), along with a lightweight decoder that reconstructs the original image from the latent representation and mask tokens. Second, we find that masking a high proportion of the input image, e.g., 75%, yields a nontrivial and meaningful self-supervisory task. Coupling these two designs enables us to train large models efficiently and effectively: we accelerate training (by 3× or more) and improve accuracy. Our scalable approach allows for learning high-capacity models that generalize well: e.g., a vanilla ViT-Huge model achieves the best accuracy (87.8%) among methods that use only ImageNet-1K data. Transfer performance in downstream tasks outperforms supervised pretraining and shows promising scaling behavior.

本文提出了面向计算机视觉的可扩展自监督学习方法 **MAE（Masked Autoencoder，掩码自编码器）**：随机遮蔽输入图像的大部分区域（patch），并重建缺失区域的像素值。MAE 围绕两项核心设计展开：

1. **非对称编解码架构**：编码器仅处理可见的图像块（不包含 mask token），大幅降低计算开销；由一个轻量级解码器结合潜表示与 mask token 重建原图像素。
2. **极高的掩码比例（如 75%）**：由于图像空间存在极高冗余，高比例掩码能构造出真正具有挑战性、需要语义理解的自监督代理任务。

两项设计协同作用，使大模型预训练提速 **3 倍以上**，同时显著提升下游表征精度：仅使用 ImageNet-1K 数据训练的 ViT-Huge 取得了 87.8% 的优异准确率，并在目标检测、语义分割等下游迁移任务中超越有监督预训练。

---

## II. Contributions & Insights

<figure>
  <img src="/assets/img/posts/image-20231017153918052.png" alt="MAE architecture overview" loading="lazy">
  <figcaption>图 1：MAE 非对称编解码架构示意图</figcaption>
</figure>

<figure>
  <img src="/assets/img/posts/image-20231017155353217.png" alt="MAE reconstruction examples on ImageNet" loading="lazy">
  <img src="/assets/img/posts/image-20231017155416570.png" alt="MAE reconstruction examples on COCO" loading="lazy">
  <figcaption>图 2 & 图 3：高掩码率（75%–80%）下的 MAE 像素重建效果示例</figcaption>
</figure>

文章在对比 NLP 与 CV 的掩码自监督任务时指出了几个关键洞察：

1. **信息密度的差异**：自然语言是高度浓缩的离散符号，遮蔽少量词（如 BERT 的 15%）就足够迫使模型学习复杂语义；而图像属于连续自然信号，相邻像素空间冗余极高，如果只遮蔽一小部分，模型无需理解高层语义、仅靠局部纹理插值即可蒙混过关。因此视觉掩码需要极高的掩码比例（75%）来消除冗余。
2. **解码器角色的不同**：在 BERT 中，解码器预测的是富含语义的离散词元，因此只需简单 MLP；但在视觉中，解码器重建的是低语义层次的像素空间，解码器的设计会直接影响编码器潜表征的语义抽象水平。
3. **非对称效率优势**：将大量 mask token 推迟到轻量级解码器中引入，使得重量级 ViT 编码器只需处理 25% 的可见 patch，预训练速度提升超过 3 倍且显存开销大幅下降，使大规模 ViT 扩展成为可能。

---

## III. Related Work Evolution

在梳理 MAE 之前，可以结合相关工作看这一脉络的演进（参考自知乎相关讨论）：

### 3.1 iGPT

OpenAI 的 iGPT 尝试把图像重采样成类似色块的离散序列送入 Transformer 做自回归 / BERT 式预训练，但由于像素色块序列过长、图像分辨率被大幅压缩（形似打码），从输入端就损失了大量细节信息。

<figure>
  <img src="/assets/img/posts/image-20231017171107668.png" alt="iGPT input mosaic representation" loading="lazy">
  <img src="/assets/img/posts/image-20231017171213482.png" alt="iGPT pretraining comparison" loading="lazy">
</figure>

### 3.2 ViT (Masked Patch Prediction)

ViT 将图像划分为固定大小的 patch 并线性投影为 token，配合位置编码优雅地接入 Transformer。实际上 ViT 在论文附录中也尝试过遮蔽 50% patch 并预测像素均值、马赛克或像素值（L2 损失），但当年并未取得超越有监督预训练的效果（主要受限于掩码比例、解码器结构及优化策略）。

<figure>
  <img src="/assets/img/posts/image-20231017171446756.png" alt="ViT architecture" loading="lazy">
  <img src="/assets/img/posts/image-20231017171624478.png" alt="MAE masking ratio ablation" loading="lazy">
</figure>

### 3.3 BEiT

BEiT 沿用了 BERT 思路，借助预先训练好的 dVAE tokenizer 将图像 patch 离散化为 visual token，然后遮蔽最多 40% 的 patch 并预测离散词元 ID。BEiT 同样实验过直接回归像素，但效果出现下降——当时猜测是直接回归像素会让编码器最后几层过于关注局部细节；而 MAE 通过**独立非对称解码器**漂亮地化解了这一矛盾。

<figure>
  <img src="/assets/img/posts/image-20231017172345508.png" alt="BEiT pipeline" loading="lazy">
</figure>

---

## IV. MAE Approach

### 4.1 Masking

与 ViT 一致，将图像均匀切分为互不重叠的 patch 网格，按**均匀分布进行无放回随机采样（Random Sampling）**并遮蔽高比例（如 75%）的 patch。高掩码率有效消除了空间冗余，避免通过邻近像素外推就能轻松作答；均匀采样则避免了图像中心区域被过度聚焦的偏差。

### 4.2 MAE Encoder

编码器是一个标准 ViT，但**只接收未被遮蔽的可见 patch**。将可见 patch 经线性投影并叠加位置编码后送入 Transformer 块。由于仅需计算约 25% 的 token，编码器的计算量与显存消耗大幅降低。

### 4.3 MAE Decoder

解码器同时接收两类输入：（1）编码器输出的可见 patch 潜表示；（2）共享的可学习 **mask token** 向量（代表待预测的缺失位置）。为完整序列的所有 token 重新加上位置编码，以指明各个 mask token 在原图中的二维坐标，随后经过若干 Transformer 块进行重建。

由于解码器仅在预训练阶段使用（下游任务只保留编码器），它可以设计得非常轻量化——默认配置仅 8 层、宽度 512 维，单 token 计算量不到 ViT-Large 编码器的 10%。

### 4.4 Reconstruction Target

解码器最后通过一层线性投影输出每个被遮蔽 patch 的像素值向量，并计算像素空间上的**均方误差（MSE）**，且**仅在被遮蔽的 patch 上计算损失**（与 BERT 一致）。

作者还对比了**逐 patch 像素归一化（normalized pixels）**变体：计算每个 patch 内像素的均值和标准差并对目标像素做标准化，实验证明这能局部增强对比度并进一步提升表征质量。

### 4.5 Simple Implementation

MAE 的实现无需任何稀疏张量算子：

1. 为所有 patch 生成 token 并加上位置编码；
2. 随机打乱（shuffle）token 列表，截取前 25% 送入编码器；
3. 编码完成后拼上 mask token 列表，并按逆置换（unshuffle）恢复原始空间顺序；
4. 加上解码器位置编码后送入轻量解码器重建像素。

整个过程仅涉及极快的张量索引与重排操作，几乎没有额外开销。

---

## V. ImageNet Experiments

实验使用 ViT-Large（ViT-L/16）作为消融主干网络。相比从头训练容易过拟合的 ViT-L，经 MAE 预训练后微调的准确率大幅领先：

<figure>
  <img src="/assets/img/posts/image-20231017181716263.png" alt="ViT-L from scratch vs MAE fine-tuning" loading="lazy">
</figure>

### 5.1 Main Properties

#### Masking Ratio

实验表明最佳掩码比例高达 **75%**，在 Linear Probing 与 Fine-tuning 两项评估下均表现最优，这与 BERT 的 15% 以及此前视觉研究常用的 20%–50% 形成鲜明对比。

<figure>
  <img src="/assets/img/posts/image-20231017181931132.png" alt="Masking ratio effect on fine-tuning and linear probing" loading="lazy">
</figure>

#### Decoder Design

默认 MAE 解码器非常轻量，仅包含 8 个 Transformer 块、隐藏维度为 512-d（见表 1 灰色高亮行），每个 token 的 FLOPs 仅为 ViT-L（24 层、1024-d）的 9% 左右。因此即便解码器需要处理全部 token，它在总计算量中依然只占很小比例。

<figure>
  <img src="/assets/img/posts/image-20231017183521912.png" alt="Decoder depth and width ablation" loading="lazy">
</figure>

#### Mask Token

不在编码器中放入 `[M]` mask token、而是推迟到轻量解码器中使用，是 MAE 的关键效率设计。表 1c 显示该设计不仅将整体预训练 FLOPs 降低了 3.3 倍（实际时钟加速达 2.8 倍），而且精度还略有提升。

<figure>
  <img src="/assets/img/posts/image-20231017184706232.png" alt="Mask token and reconstruction target ablations" loading="lazy">
</figure>

#### Reconstruction Target

表 1d 对比了不同重建目标：对每个 patch 做像素归一化能有效提升准确率；而使用 PCA 系数则导致精度下降，说明保留高频细节对于视觉表征学习是有益的。此外，直接预测像素省去了 BEiT 中耗时且依赖海量额外数据的 dVAE 分词器预训练阶段。

#### Mask Sampling Strategy

在随机采样（Random）、分块采样（Block-wise）和网格采样（Grid-wise）三种掩码策略中：**简单随机采样**在 75% 高掩码率下取得了最佳的表征质量与加速收益。分块采样在 75% 比例下过难导致退化，而规则网格采样又过于简单、容易通过插值完成，不利于学到强语义特征。

### 5.2 Summary

除上述消融外，原文还验证了 ViT-Base / ViT-Large / ViT-Huge 的扩展曲线、部分微调（Partial Fine-tuning）策略，并在 COCO 目标检测/实例分割、ADE20K 语义分割等下游迁移任务上全面超越了有监督预训练基线，展现出良好的可扩展性（Scaling Behavior）。
