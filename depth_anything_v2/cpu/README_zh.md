# Depth Anything V2 Small · M5 CPU 推理

[English](README.md) · **简体中文** · [计时和精度](results.csv) · [分轮结果](trials.csv) · [量化流程](../README_zh.md)

**建议先用 `float`。** 它读取同一份 12.84 MB 的 INT3 G32 文件，将权重一次性展开为 FP32，再用 M5 的 SME 矩阵指令计算。相对原加载器，单张耗时从 399.05 降到 169.80 ms，提速 2.35×。在 DA-2K 上，全部 2,068 对像素的对错均与原加载器一致。无需本地编译时可先试 `sdpa`。

| 路径 | 计算方式 | 整张 ms | 模型 ms | 整张 P95 ms | 对原加载器 | 答对 / 2,068 |
|---|---|---:|---:|---:|---:|---:|
| teacher | 浮点教师 | 399.82 | 385.96 | 489.80 | 1.00× | — |
| torch | INT3 展开为 FP32 | 399.05 | 385.41 | 495.92 | 1.00× | 1950 (94.29%) |
| sdpa | 仅换 PyTorch SDPA | 273.96 | 260.50 | 332.36 | 1.46× | — |
| float | SME FP32 | 169.80 | 155.88 | 213.44 | 2.35× | 1950 (94.29%) |
| row | SME W8A8 + FP32 | 153.68 | 139.97 | 191.21 | 2.60× | 1937 (93.67%) |

**速度与误差怎么取舍**

- 相比优化后的 `float`，`row` 每张再省 16.13 ms，额外加速 1.10×。如果需要保持原来的像素排序表现，建议保留 `float`。
- `float` 和 `row` 共用分块注意力、残差融合和深度头。只有 `row` 把 48 个线性层的权重按输出通道再次舍入为 INT8，按 token 动态量化激活。两者的 ViT 块参数数组分别为 85.21 和 21.68 MB。这不含深度头、临时缓冲区、加载峰值和其他进程内存。
- `row` 对原加载器多答对 4 对、少答对 17 对，准确率变化 -0.63 个百分点。按图像配对重采样 10,000 次的 95% 区间为 [-1.07, -0.20] 个百分点。此区间只反映图像抽样波动。
- 在计时用的 24 张图上另行比较完整输出，用误差图的 L2 范数除以原加载器深度图的 L2 范数。中位数和最大值分别为 `sdpa` 3.80e−7 / 1.65e−6、`float` 4.53e−7 / 1.98e−6、`row` 1.18% / 10.53%。这是相对原模型的偏移，不衡量真实距离误差。仅凭稀疏点对容易漏掉整图变化。

## 如何加速

1. 保留原始长宽比，短边 518，边长对齐到 14 的倍数。保留 CLS，补齐的 token 在注意力中屏蔽。与 Whisper Tiny 共用 [SME 算子](../../whisper/cpu/integer.cpp)，两者宽度都是 384，均有 6 个 64 维注意力头。每次只计算 64 个查询位置，避免写出各头完整的注意力矩阵。
2. 在 [ViT 后端](depth.cpp) 中将残差、LayerScale、归一化和下一层的输入排列合并。按第 3、6、9、12 层提取特征，保留原来的最终归一化和 DPT 投影。
3. DPT 中步长为 1 的 3×3 卷积直接按 32 个相邻像素计算，边界补零。最后的卷积、ReLU 和 1×1 投影合并，省去整张 32 通道高分辨率中间图。深度头仍用 FP32。没有重新校准或缩小图像。

## 本地运行

在本目录使用独立 Python 环境。下载 [INT3 G32](https://huggingface.co/wwangyyff/depth-anything-v2-small-lowbit) 到上级目录。已有上游源码时跳过克隆。前四行无需 SME。后续命令仅在 Apple M5、macOS 26.5.2、Apple clang 21 和 Python 3.13.13 上验证，依赖 512 位 SME 流模式及系统调度库。使用本机编译产物，保留仓库的 Whisper C++ 源文件，无需安装 Whisper。支持 batch 1，含 CLS 最多 16,384 个 token。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/DepthAnything/Depth-Anything-V2.git ../Depth-Anything-V2-main
Q=../depth-anything-v2-small-int3-g32.npz
python portable.py sdpa "$Q" input.jpg depth.npy
sh build.sh
python check.py "$Q"
python portable.py float "$Q" input.jpg depth.npy
python portable.py row "$Q" input.jpg depth_w8.npy
```

`check.py` 检查 63 组卷积边界、4 种 INT8 投影及 5 个尺寸的四层特征和完整输出。保存的 NPY 是原图分辨率的相对逆深度，值越大越近。

## 复测

按[上一级说明](../README_zh.md)准备 DA-2K 压缩包和教师文件。以下命令在同一个终端顺序执行。汇总写入 `runs/summary/`。测试文件 SHA-256 为 `891c982ed8fe4b558fd2577808386d3bf38da2e3ce4d463128b615caa13b026e`。

```bash
mkdir -p runs
Z=../DA-2K.zip
for k in torch float row
do
  python evaluate.py "$k" "$Q" "$Z" "runs/$k.csv"
done
python map_check.py "$Q" "$Z" runs/maps.csv
python timing.py "$Q" ../depth_anything_v2_vits.pth "$Z" runs/timing.csv
python report.py runs
```

计时从解码后的 BGR 数组到原始分辨率的深度图，包括预处理、模型和输出插值，不含加载、编译、图像解码和保存。PyTorch 设 8 线程，OpenCV 设 1 线程，自写内核最多分配 10 个并行任务。各路径使用各自的执行配置，倍数包含调度差异。固定种子 2301，先热身 2 张，再用相同 24 张图跑 3 轮，打乱图像和路径顺序。报告各轮平均耗时的中位数，P95 汇总每条路径的 72 次调用。

精度单独跑完 1,033 张图，比较 2,068 个点对，平手记错。破折号表示这次没有复跑该路径的全量精度。DA-2K 在开发过程中多次查看过，数据用于工程复核。所有路径均为 CPU 推理，未调用 Metal、MPS 或 CUDA。

在 M5 接入电源并充电时复测。没有锁定 CPU 频率，绝对耗时可能随负载和温度变化。
