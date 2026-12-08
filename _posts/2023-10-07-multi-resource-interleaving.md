---
layout: post
title: "深度学习训练的多源交错学习笔记（Muri）"
archived: true
tags: [paper reading, deep learning, systems]
---

> **Paper:** *Muri: Multi-Resource Interleaving for Deep Learning Training* (SIGCOMM 2022)

## I. Abstract

> Training Deep Learning (DL) model requires multiple resource types, including CPUs, GPUs, storage IO, and network IO. Advancements in DL have produced a wide spectrum of models that have diverse usage patterns on different resource types. Existing DL schedulers focus on only GPU allocation, while missing the opportunity of packing jobs along multiple resource types. We present Muri, a multi-resource cluster scheduler for DL workloads. Muri exploits multi-resource interleaving of DL training jobs to achieve high resource utilization and reduce job completion time (JCT). DL jobs have a unique staged, iterative computation pattern. In contrast to multi-resource schedulers for big data workloads that pack jobs in the space dimension, Muri leverages this unique pattern to interleave jobs on the same set of resources in the time dimension. Muri adapts Blossom algorithm to find the perfect grouping plan for single-GPU jobs with two resource types, and generalizes the algorithm to handle multi-GPU jobs with more than two types. We build a prototype of Muri and integrate it with PyTorch. Experiments on a cluster with 64 GPUs demonstrate that Muri improves the average JCT by up to 3.6× and the makespan by up to 1.6× over existing DL schedulers.

训练深度学习（DL）模型通常需要多种硬件资源协同配合，包括 CPU、GPU、存储 IO 与网络 IO 等。随着 DL 模型的演进，不同任务对各类资源的消耗模式差异巨大；而现有的 DL 集群调度器大多只关注 GPU 分配，忽略了跨多种资源协同打包优化的机会。

为此，论文提出了面向 DL 工作负载的多资源集群调度器 **Muri**。与大数据调度器在空间维度上拆分打包作业不同，Muri 充分利用深度学习训练任务独特的**分阶段迭代计算模式（staged, iterative computation pattern）**，在**时间维度**上将不同作业交错调度到同一组硬件资源上。对于单 GPU 双资源场景，Muri 将分组问题建模为图的最大加权匹配并用 **Blossom 算法**求最优解；对于多于两种资源类型及多 GPU 作业，进一步推广为多轮分组与分桶调度算法。在 64 卡 V100 集群上的实验表明，Muri 相比现有 DL 调度器可将平均作业完成时间（JCT）加速高达 3.6×、总完工时间（makespan）加速高达 1.6×。

**CCS Concepts:**
- Computer systems organization → Cloud computing
- Computing methodologies → Machine learning

---

## II. Introduction & Motivation

### 2.1 现有 DL 调度器的局限性

深度学习训练任务在一次迭代（iteration）中通常涉及四类硬件资源：

- **存储 IO**：从本地或远程存储读取训练数据；
- **CPU**：执行数据预处理或环境仿真（如强化学习）；
- **GPU**：执行前向传播与反向传播计算；
- **网络 IO**：分布式训练中各节点间的梯度同步通信。

早期典型模型（如 ResNet）的计算瓶颈主要集中在 GPU 上，因此传统调度器默认 GPU 是唯一瓶颈资源。但在如今多样化的模型生态下，这一假设不再成立：

- 面向边缘设备的微型模型在 GPU 上执行极快，瓶颈往往在**存储 IO**（数据读取喂不饱 GPU）；
- 强化学习（RL）策略训练需要大量环境仿真，**CPU** 耗时远高于 GPU 神经网络计算；
- 大模型分布式训练中，梯度同步通信可能占到训练时间的 90%，**网络 IO** 成为主要瓶颈。

若仅做 GPU 独占调度，其他资源将被严重闲置；而如果仅凭“GPU 共享”把多个作业塞进同一张卡，却不考虑其他资源的竞争（例如两个同为存储 IO 密集型的作业并发抢占磁盘带宽），反而会让单作业速度减半，导致平均 JCT 恶化（如 FIFO 串行平均 JCT 为 $(1+2)/2 = 1.5$，而盲目并发竞争后两者 JCT 均变为 2）。

### 2.2 契机：多资源时间交错（Multi-Resource Interleaving）

<figure>
  <img src="/assets/img/posts/image-20231004170707005.png" alt="Profiling of four DL models across four resource types" loading="lazy">
  <figcaption>表 1：四种典型 DL 模型在单次迭代中各阶段的资源占用时间比例（使用 PyTorch Profiler 测量）</figcaption>
</figure>

分析表明，DL 训练每次迭代内部各个阶段分别高度占用某一种特定资源。与大数据作业（如 Spark）按峰值需求做粗粒度**空间共享**不同，DL 作业的周期性迭代特征使我们能够在**时间维度**上实现细粒度交错：

<figure>
  <img src="/assets/img/posts/image-20231004173022211.png" alt="Spatial packing vs temporal multi-resource interleaving" loading="lazy">
  <figcaption>图 1：空间打包（串行执行）与时间维度多资源交错（4 个异构瓶颈作业并发重叠）对比</figcaption>
</figure>

如图 1(b) 所示，A、B、C、D 四个分别受限于不同资源的作业可以错开阶段并发运行在同一组资源上，理论上将吞吐量提升 4 倍。由于训练是不断重复相同迭代的过程，调度决策只需在作业级制定一次即可长期复用，调度开销极低。

### 2.3 多资源交错 vs. 作业内流水线（Pipelining）

<figure>
  <img src="/assets/img/posts/image-20231004174813025.png" alt="Multi-resource interleaving vs intra-job pipelining" loading="lazy">
  <figcaption>图 2：作业内流水线（Pipelining）与作业间多资源交错（Interleaving）正交互补</figcaption>
</figure>

已有系统（如 ByteScheduler、BytePS）探索了**作业内多资源流水线**，即重叠同一作业的数据预取与计算、反向传播与梯度同步。Muri 提出的**作业间多资源交错**与之正交互补：当单个作业受限于某一特定瓶颈资源（例如作业 A 网络未打满、作业 B GPU 利用率低）或因数据依赖无法完全重叠内部阶段时，通过作业间交错依然能把空闲资源填满（如图 2(c) 中吞吐提升至 $11 / 6.5 \approx 1.7\times$）。

### 2.4 实测示例与技术挑战

<figure>
  <img src="/assets/img/posts/image-20231004175651881.png" alt="Throughput comparison of ShuffleNet, A2C, GPT2, VGG16" loading="lazy">
  <img src="/assets/img/posts/image-20231004175909094.png" alt="Workloads configuration table" loading="lazy">
  <figcaption>表 2 & 表 3：ShuffleNet（存储瓶颈）、A2C（CPU 瓶颈）、GPT-2（GPU 瓶颈）与 VGG16（网络瓶颈）在 16 张 V100 上交错训练的实测吞吐提升（总归一化吞吐达 2×）</figcaption>
</figure>

值得一提的是，多资源交错并不会显著增加显存占用：由于交错执行错开了各作业峰值激活显存出现的时刻，上述四个作业交错运行时的峰值 GPU 显存相比单独运行 GPT-2 仅增加不到 10%。

落地多资源交错面临四个主要技术挑战：
1. 不同阶段重排顺序会影响交错加速比；
2. 需要精确量化一组作业之间的交错效率；
3. 大规模集群中作业组合空间呈指数增长，需高效分组算法；
4. 多 GPU 分布式作业存在作业内同步，跨组交错会引发严重的级联减速效应。

---

## III. Muri Overview

<figure>
  <img src="/assets/img/posts/image-20231004181441656.png" alt="Muri system architecture" loading="lazy">
  <figcaption>图 3：Muri 系统整体架构</figcaption>
</figure>

Muri 架构包含调度器（Scheduler）与执行器（Executor）两大核心部分：

### 3.1 Muri Scheduler

调度器维护待调度作业队列，由三个组件构成：

- **资源分析器（Resource Profiler）**：当新作业首次提交时，通过试跑若干次迭代（数十次即可稳定），利用 PyTorch Profiler 测出单次迭代各资源阶段耗时；同类模型作业可直接复用历史 Profile，并据此估算不同作业组合的交错效率。
- **作业调度器（Job Scheduler）**：周期性或在作业到达/完成事件时触发，基于多轮作业分组算法与优先级策略（SRSF / 2D-LAS）决定哪些作业配对共享资源。
- **工作节点监控器（Worker Monitor）**：采集各机器可用资源容量、GPU 数量与拓扑结构，并跟踪作业运行状态与异常恢复。

### 3.2 Muri Executor

每台计算节点部署一个 Muri 执行器，负责接收调度器下发的分组与放置方案，控制同一组作业在单进程单 CUDA Context 中错峰执行各资源阶段，并向监控器汇报迭代进度与故障事件。

---

## IV. Muri Design

### 4.1 基础情形：双资源单 GPU 作业调度

<figure>
  <img src="/assets/img/posts/image-20231004184711279.png" alt="Interleaving jobs with two resource types" loading="lazy">
  <figcaption>图 4：双资源（CPU / GPU）单卡作业交错示例（Plan 1 互补完美重叠 vs. Plan 2 同类资源争用）</figcaption>
</figure>

#### 阶段交错与同步屏障

将作业 A 的 CPU 阶段与作业 B 的 GPU 阶段重叠、作业 A 的 GPU 阶段与作业 B 的 CPU 阶段重叠。在重叠阶段后插入同步屏障，避免两个作业同时争抢同一种资源导致降速。

#### 量化交错效率 $\gamma$

记作业 $i$ 使用资源 $j$ 的时间为 $t\_i^j$。交错两个作业完成一次联合迭代的总耗时 $T$ 为：

$$
T = \max(t_0^0, t_1^1) + \max(t_0^1, t_1^0)
$$

资源 $j$ 的空闲时间比例为 $(T - t\_0^j - t\_1^j)/T$。取两种资源的平均非空闲比例，定义**资源交错效率（Interleaving Efficiency）** $\gamma$：

$$
\gamma = 1 - \frac{1}{2} \sum_{j=0}^{1} \frac{T - t_0^j - t_1^j}{T}
$$

在图 4 中，A 与 B 互补交错，CPU 与 GPU 均无空闲，$\gamma = 1.0$；而 A 与 C 均重度消耗 CPU，GPU 有一半时间空闲，$\gamma = 1 - (0 + 0.5)/2 = 0.75$。

#### 转化为最大加权匹配问题

构建无向加权图 $G=(V, E)$：每个顶点 $v \in V$ 代表一个作业，每条边 $(u, v)$ 的权重为二者的交错效率 $\gamma\_{u,v}$。由此，寻找总效率最高的分组方案等价于求图 $G$ 的**最大加权匹配（Maximum Weight Matching）**，可用 **Blossom 算法**在 $O(|V|^3)$ 多项式时间内求得全局最优解。

<figure>
  <img src="/assets/img/posts/image-20231007093508125.png" alt="Mapping job grouping to maximum weight matching" loading="lazy">
  <figcaption>图 5：将作业分组映射为图的最大加权匹配问题并用 Blossom 算法求解</figcaption>
</figure>

（注：作者刻意避免把 3 个以上作业融合后再去匹配，以防分组搜索空间膨胀与同步控制过于复杂，在双资源下每组仅配对 2 个作业。）

### 4.2 一般情形：多资源与多 GPU 作业调度

#### 扩展至 $k$ 种资源类型

<figure>
  <img src="/assets/img/posts/image-20231007101103406.png" alt="Ordering jobs with four resource types" loading="lazy">
  <figcaption>图 6：四种资源类型下不同交错顺序对总迭代时长的影响</figcaption>
</figure>

当扩展到 $k$ 种资源（如存储 IO、CPU、GPU、网络 IO，$k=4$）时，需要解决两个新问题：

1. **交错排序问题**：不同阶段排序会导致不同的重叠效果（见图 6）。由于 DL 任务资源种类 $k$ 很小，直接枚举所有排列选最优排序即可。选定排序后，$p$ 个作业联合迭代一次的时长与交错效率推广为：

$$
T = \sum_{j=0}^{k-1} \max_{i=0}^{p-1}\left(t_i^{(i+j) \bmod k}\right)
$$

$$
\gamma = 1 - \frac{1}{k} \sum_{j=0}^{k-1} \frac{T - \sum_{i=0}^{p-1} t_i^j}{T}
$$

2. **$k$ 维超图匹配 NP-hard 问题**：$k > 2$ 时寻找最优 $k$-作业分组等价于 $k$ 维均匀超图的最大加权匹配，属于 NP-hard 问题。Muri 设计了**基于 Blossom 的多轮归并启发式算法**（Algorithm 1）：一共执行 $\log\_2 k$ 轮匹配，每轮用 Blossom 算法在普通图上两两配对并将每对节点合并为一个虚拟节点，下一轮再继续匹配合并，总时间复杂度仅为 $O(n^3 \log\_2 k)$。

```text
// k: 资源类型数量
Initialize an empty graph G
jobs <- JobQueue.dequeue(n)
for job in jobs:
    G.addNode(job)

// 执行 log2(k) 轮两两匹配与节点合并
for i from 0 to log2(k) - 1:
    for each pair (u, v) in G.nodes():
        weight <- ComputeInterleavingEfficiency(u, v)
        G.addEdge(u, v, weight)
    M <- G.ComputeMaximumWeightedMatching()  // Blossom 算法
    for each pair (u, v) in M:
        w <- MergeNode(u, v)
        G.removeNode(u)
        G.removeNode(v)
        G.addNode(w)
```

#### 处理多 GPU 分布式作业

<figure>
  <img src="/assets/img/posts/image-20231007113922631.png" alt="Cascading slowdown in multi-GPU interleaving" loading="lazy">
  <figcaption>图 7：多 GPU 作业跨组交错引发的同步等待与级联拖慢</figcaption>
</figure>

在数据并行分布式训练中，作业速度受制于其最慢的 worker。如果一个多 GPU 作业在不同卡上分别与不同的其他作业混部，作业内梯度同步就会与作业间交错相互耦合，产生**级联拖慢效应**。为彻底规避此问题，Muri 将多 GPU 作业按所需 GPU 数（通常为 2 的幂）**分桶（Bucketing）**，仅在相同 GPU 需求大小的桶内执行多轮分组算法，避免跨组打包。

#### 优化平均 JCT 与实际资源归一化

- **优先级调度**：为防止队头阻塞（HOL），Muri 结合 **SRSF**（作业时长已知时，优先级 $p\_i = r\_i \cdot g\_i$，其中 $r\_i$ 为剩余时间，$g\_i$ 为 GPU 数）与 **2D-LAS**（作业时长未知时，$p\_i = a\_i \cdot g\_i$，其中 $a\_i$ 为已服务时间），优先出队高优先级作业再交错分组。
- **实际重叠处理**：实际 Profiler 测出的各资源时间曲线存在部分重叠与噪声，Muri 将各资源使用率按峰值归一化，并在每个时间片取利用率最高的资源作为主导资源（低于阈值则滤零），从而提取出清晰的阶段耗时。

---

## V. Implementation

Muri 原型约 7,000 行代码并与 PyTorch + Horovod 集成：

- **调度间隔**：遵循常见实践设为 6 分钟，以平摊抢占与重启开销；采用从小到大按 2 的幂次分配 GPU，减少碎片与跨节点通信开销。
- **进程与 Context 合并**：同一交错组内的多个 DL 作业运行在**同一个进程和同一个 CUDA Context** 中，既能通过 PyTorch/CUDA 异步流低开销协调阶段切换，又彻底避免了跨进程 CUDA 上下文切换开销。
- **Profile 开销可忽略**：仅需预跑数十次迭代即可获取稳定配置，而实际集群训练平均长达约 136,482 次迭代。

---

## VI. Evaluation

> 注：本节实验数据与结论整理自论文第 6 章评估部分。

实验包括两部分：在 **64 卡 V100 真实测试平台（8 机 × 8 卡，NCCL2 + RoCEv2）** 上运行从 Microsoft Philly 轨迹抽取的高负载工作负载；以及在**高保真模拟器**（与真实测试台误差 $< 3\%$）上回放更大规模的微软真实轨迹（Trace 1–4，含 992–5,755 个作业）。

对比基线覆盖作业时长已知（SRTF、SRSF）与未知（Tiresias、AntMan、Themis）两大类，分别对应 **Muri-S**（基于 SRSF）与 **Muri-L**（基于 2D-LAS）。

### 6.1 真实集群测试平台结果

<figure>
  <img src="/assets/img/posts/image-20231007165008397.png" alt="Muri performance on 64-GPU testbed" loading="lazy">
  <figcaption>表 4 & 表 5：64-GPU 集群上 Muri-S 与 Muri-L 相比各基线的平均 JCT、Makespan 与 99% 尾延迟对比</figcaption>
</figure>

- 当作业时长已知时，Muri-S 相比 SRTF 将平均 JCT 加速超过 2×、makespan 加速超 1.5×、尾部 JCT 加速超 3.3×。
- 当作业时长未知时，Muri-L 相比 Tiresias 和 Themis 将平均 JCT 加速超 2.5×、makespan 加速超 1.4×、尾部 JCT 加速超 2.5×。
- 实际加速未达到理论上限 4× 的主要原因在于：同一阶段仍会少量占用辅助资源产生轻微争用，且真实轨迹并非每时每刻都恰好凑齐 4 类异构瓶颈作业。

<figure>
  <img src="/assets/img/posts/image-20231007165432819.png" alt="Queue length, blocking index and resource utilization" loading="lazy">
  <figcaption>图 8：队列长度、阻塞指数及 IO / CPU / GPU 利用率曲线对比</figcaption>
</figure>

图 8 显示 Muri 显著缩短了等待队列长度并降低了阻塞指数（天然缓解了饥饿问题），同时明显拉高了 IO、CPU 与 GPU 的综合利用率。

### 6.2 轨迹驱动模拟与敏感性分析

<figure>
  <img src="/assets/img/posts/image-20231007171436366.png" alt="Trace-driven simulation results" loading="lazy">
  <figcaption>图 9 & 图 10：原始轨迹（Trace 1–4）与高并发满载轨迹（Trace 1'–4'，所有作业 $t=0$ 提交）上的模拟加速比</figcaption>
</figure>

在大规模模拟轨迹上，Muri-S / Muri-L 在所有轨迹上均全面胜出（平均 JCT 加速 1.13–6.15×，makespan 加速 1.00–1.65×，尾部 JCT 加速 1.21–5.37×）。在所有作业同时到达的高负载场景（Trace 1'–4'）下，资源互补配对空间更大，makespan 改进更为突出。

<figure>
  <img src="/assets/img/posts/image-20231007172701907.png" alt="Ablation on scheduling algorithm and group size" loading="lazy">
  <img src="/assets/img/posts/image-20231007173447727.png" alt="Impact of workload distribution and profiling noise" loading="lazy">
  <figcaption>图 11–14：调度算法消融（Blossom 与排序）、组内作业数（2/3/4）、作业瓶颈多样性以及 Profiling 噪声 $\epsilon$ 的敏感性分析</figcaption>
</figure>

消融与敏感性实验进一步验证了：

1. **排序与 Blossom 算法均不可或缺**：去掉 Blossom 后平均 JCT 变差 14%、makespan 变差 6%；最差排序更是明显拖慢执行。
2. **组内规模权衡**：3 作业分组的交错收益有时不足以抵消同步协调开销，而 4 作业分组在涵盖 4 类资源后能带来显著收益。
3. **工作负载异构性越多，加速越显著**：包含全部 4 种瓶颈类型时，Muri-S 相对 SRTF 提速 2.26×，Muri-L 相对 Tiresias 提速 3.92×。
4. **对 Profile 噪声鲁棒**：在真实误差区间（噪声 $\epsilon < 0.2$）内，平均 JCT 波动不足 1%。

---

## VII. Conclusion

Muri 抓住了深度学习训练任务分阶段迭代的计算特点，将大数据领域“空间打包”的思路转化为时间维度的**多资源交错调度**，把配对问题抽象为最大加权匹配并用基于 Blossom 的多轮算法和分桶策略高效求解，从而在不显著增加显存消耗的前提下大幅提升了集群利用率和作业完成速度。
