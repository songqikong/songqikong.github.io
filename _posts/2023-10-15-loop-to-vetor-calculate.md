---
layout: post
title: Python 代码的向量化运算
tags: [python, tips]
---

在数值计算与深度学习数据处理中，面对矩阵运算、批量点云坐标变换或距离矩阵计算时，使用 NumPy / PyTorch 的**向量化运算（Vectorization）**往往比原生 Python `for` 循环快上数十甚至上百倍。

## 为什么 Python 循环慢？

Python 是一门动态类型解释型语言。在原生 `for` 循环中执行数值计算时，每一次迭代都会产生显著的额外开销：

1. **动态类型检查与拆箱/装箱**：每次加法或乘法都要在运行时检查对象类型、查找对应的方法分派，并创建新的 `float` / `int` 对象。
2. **非连续内存访问**：普通 Python `list` 存储的是指向堆上分散对象的指针，CPU 缓存命中率较低。
3. **解释器调度开销**：循环体本身由字节码解释执行，无法直接映射到硬件的 SIMD（单指令多数据）向量指令。

相比之下，NumPy 的 `ndarray` 与 PyTorch 的 `Tensor` 在底层使用**连续的定型内存块（contiguous typed buffer）**，向量化操作会直接调用经过高度优化的 C/Fortran 底层库（如 BLAS、LAPACK）或 CUDA 内核，在单次调用中以硬件级并行和 SIMD 指令完成整块数据的运算。

---

## 代码对比示例

以计算两组点集之间的欧氏距离矩阵（常见于点云处理中的 Chamfer Distance 或 k-NN 搜索）为例。

### 1. 原生 Python 循环写法

```python
import math
import time

N, M = 1000, 1000
a = [[i * 0.01, i * 0.02, i * 0.03] for i in range(N)]
b = [[j * 0.02, j * 0.01, j * 0.04] for j in range(M)]

t0 = time.perf_counter()
dist = [[0.0] * M for _ in range(N)]
for i in range(N):
    for j in range(M):
        dx = a[i][0] - b[j][0]
        dy = a[i][1] - b[j][1]
        dz = a[i][2] - b[j][2]
        dist[i][j] = math.sqrt(dx * dx + dy * dy + dz * dz)
print(f"Loop time: {time.perf_counter() - t0:.4f}s")
```

### 2. NumPy 向量化写法

利用 NumPy 广播机制（Broadcasting），可以完全消除双重循环：

```python
import numpy as np
import time

N, M = 1000, 1000
a_np = np.array(a, dtype=np.float32)  # (N, 3)
b_np = np.array(b, dtype=np.float32)  # (M, 3)

t0 = time.perf_counter()
diff = a_np[:, None, :] - b_np[None, :, :]  # (N, M, 3)
dist_np = np.linalg.norm(diff, axis=-1)     # (N, M)
print(f"Vectorized time: {time.perf_counter() - t0:.4f}s")
```

更进一步，如果矩阵规模很大，还可以通过矩阵乘法展开 $\|a - b\|_2^2 = \|a\|_2^2 + \|b\|_2^2 - 2 a \cdot b^\top$，把核心计算交给 BLAS `matmul`，从而大幅减少中间张量 `(N, M, 3)` 的内存占用：

```python
a_sq = np.sum(a_np ** 2, axis=-1, keepdims=True)  # (N, 1)
b_sq = np.sum(b_np ** 2, axis=-1, keepdims=True)  # (M, 1)
dist_sq = np.maximum(a_sq + b_sq.T - 2.0 * (a_np @ b_np.T), 0.0)
dist_fast = np.sqrt(dist_sq)
```

---

## 实践中的几点注意

- **优先用矩阵乘法和内置归约**：`np.dot`、`@`、`torch.cdist`、`torch.einsum` 等操作通常直接映射到 BLAS 或专用 CUDA kernel，效率高于显式广播。
- **留意广播带来的内存峰值**：例如 `(N, 1, D) - (1, M, D)` 会直接构造出大小为 $N \times M \times D$ 的临时数组，当 $N, M$ 较大时容易触发 OOM，必要时应分块（chunking）或改用展开公式。
- **无法向量化的逻辑可用 Numba / Cython**：如果算法存在强前后依赖（例如动态规划或状态机递推），无法直接写成张量运算时，可以考虑 `@numba.njit` 编译加速。
