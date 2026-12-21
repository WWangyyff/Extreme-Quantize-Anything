# Depth Anything V2 Small · G32

[English](README.md) · **简体中文** · [原始计数与字节数](results.csv) · [论文与来源](../REFERENCES.md) · [M5 CPU](cpu/README_zh.md)

在 DA-2K 上判断一对像素中哪个更近。INT3 比强 Qronos 对照多答对 **28 对**，比浮点教师少答对 18 对。数据共 1,033 张图、2,068 对像素。相等按错误计。

| 配置 | 命令名 | 文件 MB | 正确数 | 准确率 ↑ |
|---|---|---:|---:|---:|
| ViT-S 教师 | fp | 99.22 | 1,968 | 95.16% |
| Qronos INT3，固定偏置 | q3 | 12.84 | 1,914 | 92.55% |
| Qronos INT3，谱阻尼与逐块重置 | spectral3 | 12.84 | 1,922 | 92.94% |
| 完整 INT3 | full3 | 12.84 | 1,950 | **94.29%** |
| Qronos INT2 | q2 | 14.02 | 1,581 | 76.45% |
| 完整 INT2 | full2 | 14.02 | 1,831 | **88.54%** |
| Qronos 三值 | qtri | 12.78 | 1,415 | 68.42% |
| 完整三值，二次目标 | full_ternary | 12.78 | 1,712 | **82.79%** |
| 完整三值，GeoD | geod | 12.78 | 1,675 | 81.00% |

**如何读表**　INT3 还把块外部分大张量打包为 INT8，组尺度用行级 FP16 上限配合 8 位比例。其他位宽的块外权重与尺度保留 FP16，所以 INT2 文件略大。同行位宽的对照使用同样的存储方案。GeoD 是我们研究的一个三值优化器，这里效果最好的是二次目标。校准不读取 DA-2K 标签。研究过程中多次查看了 DA-2K 结果，表格属于探索性比较。

### 流程

1. 按 [文件清单](calibration.txt) 从 COCO val2017 取 256 张无标签图，中心裁剪到正方形并缩放到 518×518。每图保留 CLS 和 127 个 patch 用于拟合。
2. 顺序压缩 12 个 Transformer 块中的 QKV、注意力输出和两个 MLP 投影，共 48 个矩阵。学生用已量化前缀真实产生的输入，教师提供同位置输出。注意力输出和 MLP 末端把残差分支上已有的偏差按 LayerScale 大小折算到拟合目标里。
3. 完整整数版和二次目标三值版从原权重及连续拟合解生成候选网格，更新离散码、尺度与偏置。在第 3、6、9、12 块输出处，以学生特征为输入，用岭回归拟合教师 DPT 的四个 1×1 投影输出。
4. 普通 `q3/q2/qtri` 保留教师偏置和 DPT，不修正残差。`spectral3` 是按 Qronos 论文规则适配的另一组对照。所有成绩都从最终打包文件重新加载后计算。详细参数在 [recipes.json](recipes.json)。

### 使用

从本目录运行，建议 Linux、Python 3.12、CUDA PyTorch，完整流程需要 nvcc。下载 [Small 相对深度权重](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) 为 `depth_anything_v2_vits.pth`，将 [DA-2K.zip](https://huggingface.co/datasets/depth-anything/DA-2K) 放在本目录。准备 [COCO val2017.zip](https://cocodataset.org/#download)。无需解压。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/DepthAnything/Depth-Anything-V2.git Depth-Anything-V2-main
python run.py prepare /path/to/val2017.zip
python run.py quantize spectral3 q3 full3
python run.py evaluate fp spectral3 q3 full3
python run.py quantize q2 full2 qtri full_ternary geod
python run.py evaluate q2 full2 qtri full_ternary geod
python depth_load.py runs/full3_u8_s8.npz input.jpg depth.npy --device cpu
```

`runs/` 中的 `.scores` 包含逐对预测。完整 INT3 使用 `full3_u8_s8.npz`，完整 INT2 使用 `full2.npz`。加载器仅需网络定义和压缩文件。输出是相对逆深度，值越大表示越近。
