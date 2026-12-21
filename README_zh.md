# 极致量化 Anything

[English](README.md) · **简体中文** · [论文与上游项目](REFERENCES.md)

**🤗 Hugging Face 权重下载** · [Depth Anything V2 Small](https://huggingface.co/wwangyyff/depth-anything-v2-small-lowbit) · [Whisper Tiny](https://huggingface.co/wwangyyff/whisper-tiny-int3) · [Whisper Base](https://huggingface.co/wwangyyff/whisper-base-int3) · [Whisper Small](https://huggingface.co/wwangyyff/whisper-small-int3)

**把权重压到 INT3、INT2，甚至只剩 −1、0、+1 三个值，模型还能把原来的任务做好吗？**

从 INT8 降到 INT4，再从 INT4 降到 INT3，有些模型的表现会突然下滑。我们想知道，哪些误差可以在量化时补回来，哪些需要结合模型实际执行的任务去处理。

我们以 [Qronos（ICLR 2026）](https://arxiv.org/abs/2505.11695) 为起点，设计了一套训练后量化（PTQ）流程，分别适配了机器人动作跟踪、单目深度估计和语音识别。我们还试了 GeoD，这是我们研究的一个三值优化器。

这是一个持续更新的开源实验项目。受算力限制，目前的实验都在单张 RTX 4090 上完成，模型规模约为 167 万到 2.4 亿参数。我们做了一些直接对照，尚未系统消融每个步骤。希望这里的代码和结果能帮你判断，自己的模型值得尝试多低的位宽。

接下来，我们会优先尝试有实际压缩需求的模型，包括大语言模型和更大的图像、视频生成模型。我们也计划开发低比特推理算子，让更小的模型文件在实际使用中也能跑得更快。

## 实测结果

仓库提供量化、打包、加载和评测代码及汇总结果。模型权重和数据需从上游获取。

| 模型与使用入口 | 完整方案 | 教师文件 → 部署文件 | 压缩 | 教师 → 量化后的任务表现 |
|---|---|---:|---:|---|
| [SuperMimic Vibed](supermimic/vibed/README_zh.md) | GeoD 三值 G64 | 34.79 → 2.09 MiB | **16.7×** | 60 秒成功率 100 → 98.83%，回报 0.90582 → 0.83427 |
| [SuperMimic Transformer](supermimic/transformer/README_zh.md) | INT3 G64 | 6.68 → 0.755 MB | **8.84×** | 整段成功率 99.444 → 99.429%，回报 0.939025 → 0.936970 |
| [Depth Anything V2 Small](depth_anything_v2/README_zh.md) | INT3 G32 | 99.22 → 12.84 MB | **7.73×** | DA-2K 准确率 95.16 → 94.29% |
| [Whisper Tiny](whisper/README_zh.md) | INT3 G16 | 75.57 → 18.55 MB | **4.07×** | WER 7.50 / 16.49 → 8.31 / 18.55% |
| [Whisper Base](whisper/README_zh.md) | INT3 G16 | 145.26 → 35.17 MB | **4.13×** | WER 4.99 / 11.85 → 5.58 / 12.34% |
| [Whisper Small](whisper/README_zh.md) | INT3 G16 | 483.62 → 114.79 MB | **4.21×** | WER 3.37 / 7.48 → 3.39 / 7.71% |

压缩倍数按实际文件字节数计算，包含尺度、偏置和保留的浮点层。机器人只比较 Actor，Whisper 的基准为官方多语言检查点。MB 为十进制，MiB 为二进制。加载器将权重解包为浮点张量，文件压缩倍数不代表推理加速或显存节省倍数。G64 表示同一输出行内每 64 个输入权重共享一组量化参数。三值码为 −1、0、+1，偏置保留浮点。

## 完整流程比普通 Qronos 改善了多少

下面先固定模型、位宽和分组。普通组是我们按 [Qronos](https://arxiv.org/abs/2505.11695) 适配的直接量化版本。不同模型需要不同的网格、阻尼和数据处理。这里比较完整配方，不能把全部收益归因于单个步骤。

| 评测项目 | 配置 | 普通 Qronos | 完整流程 | 变化（百分点） |
|---|---|---:|---:|---:|
| [Vibed 60 秒成功率 ↑](supermimic/vibed/results.csv) | INT3 G64 | 99.94% | 100.00% | +0.06 |
| Vibed 60 秒成功率 ↑ | INT2 G64 | 88.07% | 97.40% | **+9.34** |
| Vibed 60 秒成功率 ↑ | 三值 G64，同用 Qronos | 0.00% | 88.89% | **+88.89** |
| [DA-2K 准确率 ↑](depth_anything_v2/results.csv) | INT3 G32，较强的谱阻尼对照 | 92.94% | 94.29% | +1.35 |
| DA-2K 准确率 ↑ | INT2 G32 | 76.45% | 88.54% | **+12.09** |
| DA-2K 准确率 ↑ | 三值 G32，二次目标 | 68.42% | 82.79% | +14.36 |
| [Whisper Tiny WER ↓](whisper/results.csv) | INT3 G16 | 9.27 / 19.65 | 8.31 / 18.55 | −0.95 / −1.11 |
| Whisper Base WER ↓ | INT3 G16 | 5.60 / 13.53 | 5.58 / 12.34 | −0.03 / −1.19 |
| Whisper Small WER ↓ | INT3 G16 | 3.58 / 7.97 | 3.39 / 7.71 | −0.19 / −0.26 |

WER 为 LibriSpeech test-clean / test-other 的词错误率（%）。变化按未取整数据计算。

**三值优化器对照**

在 Vibed 上保持完整流程不变，将 Qronos 三值换成 GeoD 后，60 秒成功率由 88.89% 升到 98.83%。在 [Transformer 的 12,949 段动作](supermimic/transformer/results.csv)上，同为 451,524 字节，失败数从 140 降到 119，平均归一化回报从 0.882847 升到 0.918259。Transformer 未跑普通 Qronos 对照。在 Depth 上，二次目标三值版 82.79% 优于 GeoD 的 81.00%。

## 从浮点教师到部署文件

```mermaid
flowchart LR
  D[校准输入] --> T[冻结的浮点教师]
  D --> S[逐步量化的学生]
  T -->|同一输入下的目标输出| Q[逐层拟合低比特权重]
  S -->|已量化前缀产生的激活| Q
  Q --> A[用学生实际特征校准浮点接口]
  T -->|动作、特征或候选词分差| A
  A --> P[打包并重新加载]
  P --> E[独立运行任务评测]
```

| 模型 | 用什么数据 | 教师监督从哪里来 | 最后校准哪里 |
|---|---|---|---|
| SuperMimic | 教师先在冻结世界模型中采样，拟合初版。初版接管后再采样，重做主干 | 同一机器人状态下教师的各层输出和动作 | 用量化主干第三次回采，岭回归拟合浮点动作头。世界模型留在线下 |
| Depth | COCO 上 256 张无标签图像，每张 128 个 token | 同位置特征与残差误差，按 LayerScale 修正输出目标 | 用学生第 3、6、9、12 块特征闭式拟合 DPT 的四个输入投影 |
| Whisper | dev-clean 的 512 条语音，教师生成伪转写，双方使用相同前缀 | 对齐编码器与解码器激活，补偿残差并校准共享词表 | 用教师与学生各自前四个候选词的相对分数，闭式调整末端 LayerNorm |

量化阶段不做梯度训练。完整流程会增加校准计算量。模型文件夹给出了具体求解器、配方、依赖和运行命令。

### 评测边界

- Vibed 的 40 个动作文件含 24 个校准文件。Transformer 在 BONES-SEED G1 中随机留出 10% 做量化评测，校准 ID 不重叠，教师可能见过评测动作。两者都未用失败案例做针对性恢复。历史 GPU 仿真和原生 CPU 复核的数值可能不同。
- Depth 评测为 1,033 张图像上的 2,068 对像素。研发中多次查看该基准，仅作探索性比较。
- Whisper 用完整的两个英文测试集。G64 正则强度不同，Small 的普通组还出现重复插入。详见[全部 G16 / G64 结果](whisper/README_zh.md)。上表采用正则强度相同的 G16。

## 开始使用

选择上表中的一个目录，在该目录单独安装。建议 Linux、Python 3.12 和 CUDA 版 PyTorch，完整离散优化需要 nvcc。各子目录说明如何从上游取得合法输入。

```bash
cd depth_anything_v2
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --help
```

无需模型或 GPU 时，可以从仓库根目录运行 `python -m unittest discover -s tests` 核对结果计算。自有新增代码采用 [MIT](LICENSE)。请一并阅读[引用与许可](REFERENCES.md)及[第三方声明](supermimic/vibed/THIRD_PARTY_NOTICES.md)。
