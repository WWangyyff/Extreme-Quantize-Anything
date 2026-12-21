# Whisper Tiny 的 CPU 推理

[English](README.md) · **简体中文** · [权重和原始评测](../README_zh.md) · [256 条结果](pooled.csv)

仅在 Apple M5、macOS 26.5.2、原生 arm64 Python 3.13 和 Apple Clang 21 上测试。需要 512 位流式向量的 SME 和系统 Accelerate。仅支持多语言 Tiny 的两份 [INT3 文件](https://huggingface.co/wwangyyff/whisper-tiny-int3/tree/main)，核对 [SHA256SUMS](SHA256SUMS)。其他 Arm CPU 请先检查指令集。G1 的 Actor 有[单独实现](../../supermimic/cpu/README_zh.md)。

## 先拆分任务再选算子

1. **逐词解码**每步只用几个向量。加载时把八个三位码的位平面重排为三个字节，计算时用 NEON 移位和掩码提取。对每组激活同时编码整数主值和低位残差，SDOT 两次累加后按组恢复尺度并修正零点。共享词表单独处理，保留均值校正。见 [neon.cpp](neon.cpp)、[native.cpp](native.cpp) 和 [projection.py](projection.py)。
2. **并行编码**同时处理很多位置。V3 先展开 FP32，预排 32 × 32 权重块，SME 做外积。注意力每次取 64 个查询，融合残差、归一化、MLP 和布局变换，直接写跨注意力 K/V。早期 [64 条对照](prior.csv) 中，G64 完整档从 63.25 降到 45.42 ms，文字未变。该轮浮点教师也从 73.37 降到 56.20 ms，布局优化对浮点也有效。
3. **只换编码器线性层和 K/V 预计算**。保留解码器、卷积、激活函数、浮点注意力乘法与偏置。整数版用 SME SMOPA 将两路有符号字节累加至 INT32。比较三条路径，见 [integer.cpp](integer.cpp)。
   - `group` 保留原三位码和组尺度，零点在展开时扣除，激活逐组量化到 INT8。每组部分和都要转浮点并乘尺度，G16 最慢。
   - `split` 利用这两份存档的组尺度也由整数和行系数表示。将扣除零点的码乘整数尺度，拆作 16h + l。逐位置 INT8 激活与 h、l 各做一次点积，合并后换算。保留原权重数学值，约与 V3 持平。
   - `row` 在加载时把 INT3 重建值按输出通道再量化成 INT8，每个输入位置共用一个 INT8 激活尺度。每个输出只换算一次。文件仍为 INT3，运行时线性层采用 W8A8。

## 完整档的配对结果

| 分组 | 路径 | 编码 ms | 整段 ms | WER | 相对 V3 改变的文本数 |
|---|---|---:|---:|---:|---:|
| G64 | v3 | 32.52 | 50.44 | 13.35% | 0 |
| G64 | group | 36.93 | 54.67 | 13.25% | 20 |
| G64 | split | 32.40 | 50.21 | 13.49% | 45 |
| G64 | row | 26.33 | 44.11 | 13.21% | 42 |
| G16 | v3 | 32.68 | 55.03 | 13.13% | 0 |
| G16 | group | 84.00 | 105.64 | 13.39% | 16 |
| G16 | split | 32.57 | 54.55 | 13.39% | 46 |
| G16 | row | 26.33 | 48.41 | 13.04% | 46 |

LibriSpeech test-clean 和 test-other 各 128 条，70 位说话人、4,906 个词。每次一条，英语贪心转写。含内存波形到文字和回退，不含加载或文件读取。PyTorch 4 线程，编码器提交 10 个 GCD 任务。两条预热后随机交错各组。[主测 64 条](summary.csv) 取三轮总耗时中位数，[另 192 条](extra/summary.csv) 跑一轮。按条数加权时间，词错误数合并计算。此面板用于开发，和上方早期对照、全库评测应分别报告。快速档合并补齐的部分静音，检测重复后回退，可能改变文本。

G64 的 row 相对 V3 少 7 个词错误，按说话人配对重采样 10,000 次的 WER 差 95% 区间为 −0.59 至 +0.29 个百分点，尚不能确认精度提高。替换范围常驻参数从 33.13 降到 8.42 MB，额外工作区 1.66 MB，未测进程峰值。[热缓存初始化](load.json) 中位数从 116.04 增至 158.62 ms。适合多次复用同一实例。

## 运行与验证

在本目录下单独安装。将权重放入 data，单次推理只需对应文件。输入最长 30 秒的 16 kHz WAV 或 FLAC。不生成时间戳或置信度。每个实例复用工作区，只能串行调用。

```bash
python -m pip install -r requirements.txt
sh build4.sh
python check4.py
python run4.py --key g64 --engine row --mode full sample.wav
```

复测另需两份权重和 [LibriSpeech](https://www.openslr.org/12/) 的 test-clean.tar.gz 及 test-other.tar.gz。请在仓库副本中执行，脚本会写入本地转写及覆盖汇总表。

```bash
export TINY_RELEASE="$PWD/data"
export AUDIO_DIR="$PWD/data"
python common.py
(cd extra && python ../common.py)
python check_layers.py
python verify4.py
python compare4.py
python report4.py
python pooled.py
python load4.py
```

[相同输入下的 102 次线性层对照](layers.json)最大相对范数误差低于 1.28 × 10⁻⁶。不同实现串联后，合成输入的 [K/V 相对范数差](verification.json)最高约 3.90%。归约顺序、近似函数和后续量化舍入均可能放大差异，最终仍需用独立解码的 WER 检验。
