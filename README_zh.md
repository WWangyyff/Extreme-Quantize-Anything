# 极致量化 Anything

[English](README.md) · **简体中文** · [交互演示](docs/README_zh.md) · [模型下载](#模型权重) · [实测结果](#实测结果) · [Agent Skill](#使用-agent-skill) · [论文与上游项目](REFERENCES.md)

**一个模型能压到多小，还能把原来的任务做好？** 我们把人形机器人策略、深度估计和语音识别模型压到 INT3、INT2 或三值，重新加载后比较动作、深度图和转写。

## SuperMimic Transformer · 0.755 MB，保留 99.78% 的教师回报

[**观看浮点教师与 INT3 并排仿真**](https://wwangyyff.github.io/Extreme-Quantize-Anything/?lang=zh#transformer) · [**下载 INT3 G64 权重**](https://wwangyyff.github.io/Extreme-Quantize-Anything/downloads/supermimic-g1-bones-int3-g64.zip) · [加载指南](supermimic/transformer/README_zh.md)

在 BONES-SEED 的 12,949 段 G1 仿真动作上，Actor 从 **6.679 MB 压到 0.755 MB（8.84×）**，平均归一化回报从 0.939025 变为 0.936970，整段成功率从 99.444% 变为 **99.429%**。未做真机测试。

## 2.09 MiB 的策略能让机器人跳舞吗？

![SuperMimic G1 仿真同步回放，依次为浮点、INT3、INT2 和三值策略](docs/media/motion.webp)

[SuperMimic Vibed](supermimic/vibed/README_zh.md) 的 Actor 三值化后从 **34.79 MiB 压到 2.09 MiB**，文件缩小 **16.7 倍**。上图是四个策略各自控制 G1 的 MuJoCo 仿真回放，未在真机测试。独立统计的 60 秒仿真跟踪成功率从 100% 变为 **98.83%**。在交互版切到「起身失败」，可以慢放查看三值策略在哪一刻失去平衡。

> **直接体验**　[下载仓库 ZIP](https://github.com/WWangyyff/Extreme-Quantize-Anything/archive/refs/heads/main.zip)，解压后用浏览器打开 `docs/index.html`。四个演示均可离线查看，无需 GPU、Python 或模型权重。[操作说明与素材来源](docs/README_zh.md)

## 哪些细节会先消失？

![同一张照片的原图与 Depth Anything V2 Small 浮点、INT3、INT2、三值深度图](docs/media/depth.webp)

看第二行左侧的招牌和第三行猫的尾巴。每张照片的四张深度图共用同一色阶，亮色表示更近。[Depth Anything V2 Small](depth_anything_v2/README_zh.md) 的 INT3 文件只有 **12.84 MB**，DA-2K 点对准确率为 **94.29%**。交互版支持拖动对比、切换场景和盲猜量化图，也可以[用自己的照片在 CPU 上生成对比页](docs/README_zh.md#自己的照片)。

## Whisper 听漏了哪个词？

> **FP32 / INT3 G16**　I haven't had a chance **yet** to tell you what a jolly little place I think this is.<br>
> **INT3 G64**　I haven't had a chance to tell you what a jolly little place I think this is.

这是 [Whisper Tiny](whisper/README_zh.md) 对同一句话的实际转写。G64 漏掉了 **yet**。在另一条样例里，反而只有 G64 听对了称谓。交互版可以逐句看差异，完整测试集的词错误率见下方表格。

### 模型权重

**GitHub** · [SuperMimic Transformer · BONES-SEED INT3 G64](https://wwangyyff.github.io/Extreme-Quantize-Anything/downloads/supermimic-g1-bones-int3-g64.zip) · [Apache-2.0](supermimic/transformer/README_zh.md#int3-g64)

**🤗 Hugging Face** · [Depth Anything V2 Small](https://huggingface.co/wwangyyff/depth-anything-v2-small-lowbit) · [Whisper Tiny](https://huggingface.co/wwangyyff/whisper-tiny-int3) · [Whisper Base](https://huggingface.co/wwangyyff/whisper-base-int3) · [Whisper Small](https://huggingface.co/wwangyyff/whisper-small-int3)

## 量化方法

我们以 [Qronos（ICLR 2026）](https://arxiv.org/abs/2505.11695) 为起点，让量化模型用自己实际产生的中间特征做校准，再调整少量浮点层。我们也测试了 GeoD，这是我们研究的一个三值优化器。量化实验主要用单张 RTX 4090，模型规模约为 167 万到 2.4 亿参数。[完整流程](#从浮点教师到部署文件)列出了每个任务的监督信号和评测边界。

## 使用 Agent Skill

[`agent/` 目录](agent/)里有一个[量化研究 Skill](agent/extreme-quantize-anything/SKILL.md)，用来适配新模型或诊断失败实验。案例分别标明了仓库可核对的结果、历史实验记录和未经验证的猜想。可以先看[闭环失败案例](agent/extreme-quantize-anything/references/rollouts.md)和[实验记录模板](agent/extreme-quantize-anything/references/record.md)。

用编程 Agent 打开仓库，直接发送下面任一段提示词。前两段无需 GPU、模型权重或安装依赖。

> 我的深度模型文件不能超过 13 MB，DA-2K 准确率至少要有 94%。读一下 `depth_anything_v2/results.csv`，列出满足要求的方案，解释为什么 INT2 比 INT3 占用更多空间。只使用已有数据。

> 阅读 `agent/extreme-quantize-anything/SKILL.md` 和 `whisper/results.csv`，分析 Whisper Small INT3 G64 的 WER 为什么超过 100%。区分实测现象和原因猜想，提出成本最低的同条件对照。只分析，不跑实验。

> 按 `agent/extreme-quantize-anything/SKILL.md` 的流程，用单张 RTX 4090 在两小时内把 `./my_model` 中的模型量化到 INT3。在开发集上比较浮点教师和直接 Qronos，目标是准确率下降不超过 1 个百分点。重新加载选出的打包文件，在留出集上评测一次，汇报实际字节数、任务表现和失败案例。

如需在 Codex 中跨项目复用，可把整个 `agent/extreme-quantize-anything/` 文件夹复制到 `~/.codex/skills/`，在新会话中用 `$extreme-quantize-anything` 调用。请保留仓库以供读取模型代码和 CSV。运行实验时仍按各模型的说明单独安装依赖。

## 低比特 CPU 推理加速

先从同一份 INT3 文件出发，记录原加载器的速度和输出。按计算形状选择算子，再用独立转写或闭环仿真检查行为。下面是 **Apple M5 本机纯 CPU** 数据。语音取每条平均耗时，SuperMimic 用 M5 回放 MuJoCo 仿真输入，取连续调用的单步中位数，未在 G1 真机测试，均不含加载。

| 模型 | 计算路径 | 基准 → 优化 | 加速 | 补充测量 |
|---|---|---:|---:|---|
| [Whisper Tiny G64](whisper/cpu/README_zh.md) | V3 浮点编码 → 加载时转 W8A8 | 50.44 → 44.11 ms | 1.14× | 256 条 WER 13.35 → 13.21% |
| [SuperMimic Vibed INT3 G64](supermimic/cpu/README_zh.md) | PyTorch 展开 → 分组 SDOT | 489.29 → 124.38 μs | 3.93× | 间隔调用 2.605 → 1.198 ms |
| [SuperMimic Transformer INT3 G64](supermimic/cpu/README_zh.md) | PyTorch 展开 → 分组 SDOT | 209.33 → 86.08 μs | 2.43× | 间隔调用 2.284 → 0.737 ms |
| [Depth V2 Small INT3 G32](depth_anything_v2/cpu/README_zh.md) | PyTorch 展开 → SME FP32 | 399.05 → 169.80 ms | 2.35× | DA-2K 94.29 → 94.29% |

- **Whisper** 的编码器按块复用权重。直接逐组 W3A8 的 G64 耗时反而增至 54.67 ms。加载时将编码器线性层和跨注意力 K/V 投影转为逐通道 INT8，减少中间换算。逐词解码保留 INT3 和 NEON 双点积。WER 的变化仍在样本不确定性内。
- **SuperMimic** 的小批量推理使用 Arm NEON 点积。保留三位码和组尺度，加载时把扣除零点的码展开为字节。也可直接读压缩码，或再计算一份激活残差以减小动作误差。使用 LAFAN1 校准版和原生 MuJoCo，Transformer 与下文 BONES-SEED 表的权重不同。尚无 G1 真机测速。每次调用前休眠 20 ms 的[离线复测](supermimic/cpu/paced.csv)显示，间隔调用的延迟明显高于连续调用。
- **Depth V2** 对同一份 INT3 文件按块计算注意力，融合残差和深度头卷积。计时包含预处理和输出插值，取 24 张图各跑三轮的轮均值中位数。全部 2,068 对像素判断的对错保持一致。再将线性层转为 W8A8，耗时 153.68 ms，准确率 93.67%。相比优化浮点版再加速 1.10×。计时在 M5 接入电源后完成。

> 阅读 [Agent 加速指南](agent/extreme-quantize-anything/references/acceleration.md)，先检查我的 CPU 指令集和模型输入形状，再对同一份 INT3 文件比较热循环与实际调用间隔下的中位数、P95、常驻数组和任务误差。保留失败的对照。

## 实测结果

仓库提供量化、打包、加载和评测代码及汇总结果。仓库内含 BONES-SEED 版 INT3 G1 Transformer。原始教师和数据请从上游获取。

| 模型与使用入口 | 完整方案 | 教师文件 → 部署文件 | 压缩 | 教师 → 量化后的任务表现 |
|---|---|---:|---:|---|
| [SuperMimic Vibed](supermimic/vibed/README_zh.md) | GeoD 三值 G64 | 34.79 → 2.09 MiB | **16.7×** | 60 秒成功率 100 → 98.83% |
| [SuperMimic Transformer](supermimic/transformer/README_zh.md) | INT3 G64 | 6.68 → 0.755 MB | **8.84×** | 整段成功率 99.444 → 99.429% |
| [Depth Anything V2 Small](depth_anything_v2/README_zh.md) | INT3 G32 | 99.22 → 12.84 MB | **7.73×** | DA-2K 准确率 95.16 → 94.29% |
| [Whisper Tiny](whisper/README_zh.md) | INT3 G16 | 75.57 → 18.55 MB | **4.07×** | WER 7.50 / 16.49 → 8.31 / 18.55% |
| [Whisper Base](whisper/README_zh.md) | INT3 G16 | 145.26 → 35.17 MB | **4.13×** | WER 4.99 / 11.85 → 5.58 / 12.34% |
| [Whisper Small](whisper/README_zh.md) | INT3 G16 | 483.62 → 114.79 MB | **4.21×** | WER 3.37 / 7.48 → 3.39 / 7.71% |

压缩倍数按实际文件字节数计算，包含尺度、偏置和保留的浮点层。机器人只比较 Actor，Whisper 的基准为官方多语言检查点。MB 为十进制，MiB 为二进制。上表的默认评测加载器将权重解包为浮点张量，文件压缩倍数不代表推理加速或显存节省倍数。G64 表示同一输出行内每 64 个输入权重共享一组量化参数。三值码为 −1、0、+1，偏置保留浮点。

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

在 Vibed 上保持完整流程不变，将 Qronos 三值换成 GeoD 后，60 秒成功率由 88.89% 升到 98.83%。在 [Transformer 的 12,949 段动作](supermimic/transformer/results.csv)上，同为 451,524 字节，失败数从 140 降到 119。Transformer 未跑普通 Qronos 对照。在 Depth 上，二次目标三值版 82.79% 优于 GeoD 的 81.00%。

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
