# SuperMimic · Arm CPU 推理

[English](README.md) · **简体中文** · [汇总与检查点哈希](results.csv) · [九轮计时](trials.csv) · [间隔调用](paced.csv) · [模型来源](../../REFERENCES.md)

在 Apple M5 上用单线程 C++ 和 NEON SDOT 运行两种 G1 Actor。保留原 INT3 G64 文件和 29 维浮点动作头，不加载世界模型。只做离线回放和物理仿真，未在机器人上验证。

## 怎么选

- **Vibed 优先 residual**。与 group 相比，中位数多约 12 微秒，动作均方根误差缩小约 123 倍。追求连续调用最低延迟可用 group。
- **Transformer 优先 group**。保留原始分组权重，单步约 86 微秒。row 更快，但会再次舍入权重。整数方案中 residual 的动作误差最小，计算更多，尾延迟也需留意。
- **内存紧张时试 packed**。与 group 的动作一致，常驻数组约减半。每次解包抵消了部分带宽收益。

## M5 仿真输入回放耗时（未在 G1 真机测试）

| Actor | 路径 | 中位数 μs | P95 μs | 对原加载器 | 常驻数组 MB | 动作 RMSE | 通过数 |
|---|---|---:|---:|---:|---:|---:|---:|
| Vibed | torch | 489.29 | 526.34 | 1.00× | — | 0 | 40/40 |
| Vibed | dense | 537.83 | 581.84 | 0.91× | 36.47 | 6.45e-07 | 40/40 |
| Vibed | group | 124.38 | 133.34 | 3.93× | 9.83 | 0.0165 | 40/40 |
| Vibed | row | 132.96 | 142.46 | 3.68× | 9.28 | 0.0314 | 40/40 |
| Vibed | packed | 180.42 | 190.25 | 2.71× | 4.66 | 0.0165 | 40/40 |
| Vibed | residual | 136.71 | 146.51 | 3.58× | 9.83 | 0.000134 | 40/40 |
| Vibed | teacher | 487.29 | 527.55 | 1.00× | — | 0.0752 | 40/40 |
| Transformer | torch | 209.33 | 218.85 | 1.00× | — | 0 | 32/40 |
| Transformer | dense | 236.21 | 253.40 | 0.89× | 6.69 | 1.74e-06 | 32/40 |
| Transformer | group | 86.08 | 106.35 | 2.43× | 1.84 | 0.00876 | 32/40 |
| Transformer | row | 76.12 | 89.96 | 2.75× | 1.76 | 0.0145 | 32/40 |
| Transformer | packed | 108.00 | 120.90 | 1.94× | 0.90 | 0.00876 | 32/40 |
| Transformer | residual | 131.25 | 141.44 | 1.59× | 1.84 | 6.77e-05 | 32/40 |
| Transformer | teacher | 208.50 | 216.40 | 1.00× | — | 0.0887 | 32/40 |

**计时口径**。Apple M5，macOS，Apple Clang 21，Python 3.12，PyTorch 2.7.1 单线程。每条策略从原加载器闭环中采集第 0、10、30、70 步尚未终止的输入，分别得到 160、159 组。每次一个状态，按轮随机打乱引擎和样本，每组先预热 32 次再计时，共 9 轮。计时从现成的历史观测和参考输入到 29 维动作，包含 Python 调用和原生路径的数据检查，排除模型加载、构造观测、仿真和通信。输入为各自原生格式的 CPU Tensor 或 NumPy 数组。另做每次先休眠 20 ms 的两轮复测，仅计函数调用。调度、频率、缓存和后台负载都可能影响结果。数组 MB 只统计原生实例持有的权重、尺度、辅助数组和指针表，未计工作栈、加载临时值或进程峰值。

**行为口径**。所有路径的动作 RMSE 均相对 torch，单位是策略原始输出。教师行反映教师与量化版的差异。原生 MuJoCo 3.3.7 对 LAFAN1 G1 的 40 个文件各取仓库 30 秒清单第一个起点。每条策略使用自己的后续观测，最多 1,500 步，4 × 5 ms 物理步。各路径相对原加载器均无成功变失败或失败变成功，失败时间仍可能改变。没有独立留出或多种子，不能据此确认任务等价。

Vibed 使用发布清单对应的 99 维模型。Transformer 是相同网络的 **LAFAN1 校准版**，与主表中 BONES-SEED 校准的文件哈希不同。教师本身也在此处失败 8 次。不要把本表的加速倍数和主表成功率合并为一次测量。

## 间隔调用

每次休眠 20 ms 后计时，不计休眠本身。各引擎分别运行两轮。数值是离线回放的调用延迟，不含机器人传感与通讯。相同算法在两种调用节奏下延迟差异明显，尚未分离核心调度、频率和缓存的影响。

| Actor | 路径 | 中位数 ms | P95 ms | P99 ms |
|---|---|---:|---:|---:|
| Vibed | torch | 2.605 | 3.107 | 3.445 |
| Vibed | group | 1.198 | 1.462 | 1.766 |
| Vibed | residual | 1.234 | 1.503 | 1.816 |
| Vibed | packed | 1.185 | 1.351 | 1.438 |
| Vibed | row | 1.140 | 1.421 | 1.754 |
| Transformer | torch | 2.284 | 2.587 | 2.791 |
| Transformer | group | 0.737 | 0.887 | 0.981 |
| Transformer | residual | 0.983 | 1.124 | 1.242 |
| Transformer | packed | 0.894 | 0.989 | 1.084 |
| Transformer | row | 0.672 | 0.818 | 0.962 |

## 内核选择

- teacher 使用原始浮点检查点。torch 将 INT3 文件解包到 FP32 后走既有 PyTorch 前向。dense 在相同权重上运行原生 FP32，对照框架、布局和融合影响。
- group 加载时将三位码减零点，按字节重排，保留各组尺度。每 64 个输入用一个动态 INT8 激活尺度，SDOT 累加到 INT32 后逐组浮点换算。一个字节包含一个居中码。packed 将同一码的三个位平面留在压缩形式，热循环中提取，用激活和补偿零点。
- residual 保持 group 的权重。每组激活按绝对峰值量化至 ±16,129，将整数表示为 128h + l。两次 INT8 点积在 INT32 中重组。这条路径的有效激活精度高于 INT8。与 Whisper 编码器 split 拆权重的做法不同。
- row 在加载时把权重按输出通道重量化到 INT8，输入按整行量化为 INT8。以上各路径保留浮点偏置、归一化、非线性、注意力分数和动作头。Vibed 每步处理向量，Transformer 每路 10 个 token 分为两组，每次让 5 个位置复用一块投影权重。R/H 使用不同参数，联合注意力按 R、H 拼接，读出按 H、R 拼接。

## 运行

只需 NumPy 和支持 Armv8.2-A + DotProd 的 C++17 编译器。Linux 加载器检查 [HWCAP_ASIMDDP](https://docs.kernel.org/arch/arm64/elf_hwcaps.html)，缺失时请使用原加载器。未使用 Apple SME、Accelerate、Metal 或 CUDA。请核对 [G1 具体配置](https://www.unitree.com/cn/g1/) 和 [Orin 模块](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)。Linux 和 Orin 的编译与速度仍待实机验证。请在目标设备重新编译，先做离线回放。

```bash
python -m pip install -r requirements.txt
sh build.sh
python check.py
```

从本目录运行，Python 3.10 以上。校验 130 组原生投影，含分组尾部。使用自己有权使用的 INT3 G64 文件。Transformer 需同名 JSON 中的 spec。历史观测和参考输入的顺序、单位、默认姿势和动作缩放必须与对应环境一致。以下示例只计算动作，不连接设备。

```python
import numpy as np
from arm_actor import ArmActor

actor = ArmActor("artifacts/vibed.npz", "vibed", "residual")
with np.load("runs/vibed.npz", allow_pickle=False) as replay:
    action = actor.batch(replay["h"][:1].copy(), replay["g"][:1].copy())
print(action.shape)  # (1, 29)
```

独立回放只需 NumPy 和已有输入缓存。可将下方生成的输入在有权限的设备间私下复制。两个键 h 和 g 的形状分别为 [B,10,99] 与 [B,730]，均为连续 FP32。batch 逐样本执行。

### 从仿真复测

按 [Vibed](../vibed/README_zh.md) 准备 G1 资产与 LAFAN1，并按 [Transformer](../transformer/README_zh.md) 准备 external 源码。在当前目录使用同一模拟环境的依赖。DATA 指向包含 g1_description 和 lafan1_g1 的目录。V 和 J 指向两个 INT3 文件，VF 和 JF 分别是 Vibed 教师和 Joint Muon 完整检查点。无需教师时去掉 teacher 选项和两个教师路径。原始输入缓存保留在 runs 下，不提交。归档哈希见结果表，模型和动作需自行获取。

```bash
python -m pip install -r ../transformer/requirements.txt
EXT=../transformer/external
python replay.py --data "$DATA" --external "$EXT" --out runs --steps 1500 \
  --vibed "$V" --transformer "$J" --vibed-teacher "$VF" --transformer-teacher "$JF" \
  --engines torch group residual row packed dense teacher
python bench.py --external "$EXT" --out runs --rounds 9 \
  --vibed "$V" --transformer "$J" --vibed-teacher "$VF" --transformer-teacher "$JF"
python paced.py vibed "$V" runs/vibed.npz --csv runs/vibed_paced.csv \
  --engines torch group residual packed row dense
python paced.py transformer "$J" runs/transformer.npz --csv runs/transformer_paced.csv \
  --engines torch group residual packed row dense
```
单独在设备上回放时可省去 --engines 及其取值，只比较五种原生实现，无需 PyTorch。
