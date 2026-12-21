# 极致量化 Anything · 交互演示

[English](README.md) · **简体中文** · [返回项目](../README_zh.md)

下载并解压仓库后，**用浏览器打开本地的 `docs/index.html`**，保留整个目录。GitHub 文件页会显示 HTML 源码。演示使用预先算好的结果，无需联网加载模型、字体或数据。右上角可切换中英文。要把所有内容合并为一个方便传给同学的文件，在仓库根目录用 Python 3 执行以下命令。

```bash
python docs/bundle.py runs/eqa-demo.html
```

### SuperMimic Transformer

[**观看浮点教师与 INT3 并排仿真**](https://wwangyyff.github.io/Extreme-Quantize-Anything/?lang=zh#transformer) · [**下载 INT3 G64 权重**](https://wwangyyff.github.io/Extreme-Quantize-Anything/downloads/supermimic-g1-bones-int3-g64.zip) · [加载指南](../supermimic/transformer/README_zh.md)

左侧为浮点教师，右侧为 BONES-SEED 版 INT3。每段均从第 0 帧同一状态启动，两套策略分别在原生 MuJoCo 中以 50 Hz 独立控制 G1，权重解包后用 CPU FP32 推理。画面使用相同相机位置，以 25 fps 同步回放。点击章节跳转到跳跃（0 秒）、转身（3 秒）、下蹲（7.6 秒）或举臂（13.2 秒）。

这四段是精选的成功样例。另一次 MuJoCo-Warp 仿真评测覆盖 12,949 段，平均归一化回报保留率为 **99.78%**，未做真机测试。训练数据包含 [Bones Studio](https://bones.studio/) 的动作数据。单文件版的视频可以离线观看，下载权重需要联网。

### SuperMimic Vibed

切换舞蹈、摔倒与起身、起身失败。拖动进度条对比同一时刻，或点击速度按钮在 1×、0.5× 和 0.25× 之间切换。机器人下方的数字是骨盆高度，单位为米。

四份 [SuperMimic Vibed](../supermimic/vibed/README_zh.md) 策略均从第 0 帧开始，在原生 MuJoCo 中以 50 Hz 独立闭环运行。视频每隔一帧渲染一次，以 25 fps 播放，镜头分别跟随各自的机器人。模型展开后在 CPU 上用 FP32 推理。全部为仿真，未做真机测试。下方的 60 秒统计来自单独的 MuJoCo-Warp 评测。没有针对性恢复。

| LAFAN1 动作 | 参考动作时间 | 视频时间 |
|---|---|---|
| dance1_subject2 | 12–20 s | 0–8 s |
| fallAndGetUp1_subject4 | 11–19 s | 8–16 s |
| fallAndGetUp2_subject3 | 12–19 s | 16–23 s |

最后一段的三值策略在原动作 14.96 秒触发终止，之后保留最后一帧和当时的高度。首页动图节选前两段。参见[机器人及动作来源](../REFERENCES.md#supermimic)。仓库未分发原始动作轨迹和 Vibed 权重。

### 深度图

选择五张照片之一，切换 INT3、INT2 或三值模型。拖动分界线，或选中后用方向键移动。盲猜时随机分配左右位置，可以猜哪边是量化版或直接揭晓。这里的样例用于观察细节，猜对次数不代表模型精度。

### 自己的照片

在仓库根目录使用[独立 CPU 环境](../depth_anything_v2/cpu/README_zh.md)。将[浮点教师](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)与[三份 G32 文件](https://huggingface.co/wwangyyff/depth-anything-v2-small-lowbit)下载到 `weights/`，保留原始文件名。三值版选文件名不带 GeoD 的那份。已经有上游源码时跳过克隆。

```bash
python -m pip install -r depth_anything_v2/cpu/requirements.txt
git clone https://github.com/DepthAnything/Depth-Anything-V2.git depth_anything_v2/Depth-Anything-V2-main
python docs/depth_demo.py photo.jpg weights/depth_anything_v2_vits.pth weights/
```

打开 `runs/depth-demo/index.html`。这份本地报告内嵌了**你的照片**和四张深度图。再次运行时默认覆盖，如需保留用 `--out runs/another-scene` 指定新目录。无需显卡或编译算子。输入照片宽高比限制为 1:3 到 3:1。

照片最长边限制为 1,200 像素，编码成 WebP 后重新读取。四个模型使用同一图像和原版短边 518 的预处理。每张照片用教师输出的第 1 至第 99 百分位统一截断、开平方，再使用 Inferno 色阶。深度是相对值。DA-2K 分数来自[单独评测](../depth_anything_v2/results.csv)。

### 语音转写

四条 [Whisper Tiny](../whisper/cpu/README_zh.md) 样例来自 M5 CPU 上 V3 完整模式的自由解码。切换句子查看转写、规范化后的错误数和分 144 段计算的音频均方根包络。橙色的「− yet」表示此处漏词。参考文本使用 Whisper 英文规范化器处理。下方另列 LibriSpeech test-clean 和 test-other 全量评测的词错误率。未附带原录音。

### 素材与署名

- [Mountain dog looking at you](https://commons.wikimedia.org/wiki/File:Mountain_dog_looking_at_you.jpg) · Hamoma30 · CC0
- [Shibuya Crossing](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing_2020-04-19_%282%29.jpg) · Asanagi · CC0
- [Cat in front of grass](https://commons.wikimedia.org/wiki/File:Cat_in_front_of_grass.jpg) · Asabae2752 · CC0
- [Yosemite stream](https://commons.wikimedia.org/wiki/File:Yosemite-stream.jpg) · Jon Sullivan · CC0
- [Gyoko Street at night](https://commons.wikimedia.org/wiki/File:Gyoko_Street_at_night.jpg) · 椰子之樹 · Public domain
- [LibriSpeech](https://www.openslr.org/12/) · Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · normalized excerpts and derived energy envelopes
