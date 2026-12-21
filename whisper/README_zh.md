# Whisper · INT3 G16 / G64

[English](README.md) · **简体中文** · [全部计数和耗时](results.csv) · [Small 显存与耗时](small_costs.json) · [论文与来源](../REFERENCES.md) · [Whisper Tiny · M5 CPU 加速与复测](cpu/README_zh.md)

OpenAI 多语言教师，评测为英文转写。下表每格依次为 LibriSpeech **test-clean / test-other 的词错误率 WER，单位 %，越低越好**。文件大小按十进制 MB 计算，完整流程与对应直接量化文件相差不到 2 KB。

| 模型 | 教师 WER | 分组 | 普通 Qronos | 完整流程 | 教师 → 完整 MB |
|---|---|---|---|---|---|
| Tiny | 7.50 / 16.49 | G16 | 9.27 / 19.65 | **8.31 / 18.55** | 75.57 → 18.55 |
| Tiny | 7.50 / 16.49 | G64 | 11.75 / 25.45 | **8.95 / 21.05** | 75.57 → 16.20 |
| Base | 4.99 / 11.85 | G16 | 5.60 / 13.53 | **5.58 / 12.34** | 145.26 → 35.17 |
| Base | 4.99 / 11.85 | G64 | 6.73 / 15.11 | **5.65 / 13.27** | 145.26 → 30.62 |
| Small | 3.37 / 7.48 | G16 | 3.58 / 7.97 | **3.39 / 7.71** | 483.62 → 114.79 |
| Small | 3.37 / 7.48 | G64 | 128.61 / 202.02 | **3.59 / 7.94** | 483.62 → 99.44 |

Small G64 普通组有大量重复插入。两个测试集各出现 43,314 和 71,823 个插入词，542 和 736 段解码达到长度上限。WER 允许超过 100%。这次异常只适用于该固定配方。推荐用 **G16** 看相同正则强度下的结果。

### 校准与评测

1. 从 dev-clean 确定性抽取 512 条音频，共约 58.45 分钟，切成 513 段。每个尺寸的浮点教师独立生成伪转写。校准只用声音与教师 token，参考文本只用于评分。
2. 量化编码器、解码器、自注意力、交叉注意力和共享输入输出词表。学生和教师读取相同的 token 前缀，配对实际学生激活和教师输出。普通组使用 Qronos 与原偏置。完整组补偿残差，联合调整离散码、组尺度和可用偏置，词表按通道减去并保存均值。
3. 卷积和位置张量打包为 INT8，偏置和归一化参数保留浮点。完整组在打包误差已经生效的条件下，取每个位置教师、学生各自前四个候选词，用它们的相对 logit 差闭式调整解码器末端 LayerNorm 的缩放和偏置。
4. 重载后独立贪心解码，英文、无时间戳、温度 0、批量 32。超过 30 秒的语音在低能量位置切段，拼回原语句后用 Whisper 英文规范化器评分。test-clean 共 2,620 条，test-other 共 2,939 条。WER =（替换 + 删除 + 插入）/ 参考词数。

[固定配方](recipes.json) 从 Tiny 沿用到 Base 和 Small。G16 两组正则系数均为 0.10，G64 普通组为 0.03，完整组为 0.10。G64 的差值反映整套设置。RTX 4090 上 Small 的完整 G16 / G64 量化约 79.0 / 51.0 秒，普通组 37.8 / 37.3 秒。伪标签生成另计 10.3 秒，首次编译另计 1.6 秒。四组 PyTorch 峰值分配均约 12.36 GiB。在 [Small 记录](small_costs.json) 中 `s16/s64` 表示完整组，`q16/q64` 表示普通组。CSV 的时间是解码计时，峰值为 PyTorch 分配的字节数。

### 运行

从本目录使用独立 Python 3.12 环境。预处理、量化和批量评测需要 CUDA，完整流程需要 nvcc。准备 [LibriSpeech](https://www.openslr.org/12/) 的 `dev-clean.tar.gz`、`test-clean.tar.gz`、`test-other.tar.gz`，放到当前目录。使用官方多语言 `tiny.pt`、`base.pt`、`small.pt`，按需下载。下面以 Small 为例。

```bash
python -m pip install -r requirements.txt
python -c "import whisper; whisper.load_model('small', device='cpu', download_root='.')"
python data.py dev-clean test-clean test-other
python select_asr.py
python run.py small
python transcribe_one.py runs/small/full16.npz sample.wav --device cpu
```

可用 `--method q16|full16|q64|full64` 单独运行，`--stage quantize` 只量化，`--stage evaluate` 只评测已有文件。使用 `--output` 指定新目录以避免重复运行覆盖。离线推理示例读入 16 kHz WAV 或 FLAC。`python packasr.py` 可在 CPU 上检查位打包。
