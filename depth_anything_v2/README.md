# Depth Anything V2 Small · G32

**English** · [简体中文](README_zh.md) · [Counts and bytes](results.csv) · [References](../REFERENCES.md) · [M5 CPU](cpu/README.md)

On DA-2K the task is to identify which of two pixels is closer. INT3 gets **28 more pairs right** than the stronger Qronos baseline and 18 fewer than the floating teacher. The test covers 2,068 pairs across 1,033 images. Ties count as errors.

| Recipe | CLI name | Size (MB) | Correct | Accuracy ↑ |
|---|---|---:|---:|---:|
| ViT-S teacher | fp | 99.22 | 1,968 | 95.16% |
| Qronos INT3, fixed biases | q3 | 12.84 | 1,914 | 92.55% |
| Qronos INT3, spectral damping and block resets | spectral3 | 12.84 | 1,922 | 92.94% |
| Full INT3 | full3 | 12.84 | 1,950 | **94.29%** |
| Qronos INT2 | q2 | 14.02 | 1,581 | 76.45% |
| Full INT2 | full2 | 14.02 | 1,831 | **88.54%** |
| Qronos ternary | qtri | 12.78 | 1,415 | 68.42% |
| Full ternary, quadratic objective | full_ternary | 12.78 | 1,712 | **82.79%** |
| Full ternary, GeoD | geod | 12.78 | 1,675 | 81.00% |

INT3 also packs selected large tensors outside the blocks in INT8 and stores group scales as 8-bit fractions of per-row FP16 maxima. INT2 and ternary retain FP16 extras and scales, which makes INT2 slightly larger. Packaging is matched within each bit width. The quadratic objective outperforms GeoD, a ternary optimizer we developed, on this task. Calibration does not use DA-2K labels. We inspected the benchmark repeatedly during development, so these comparisons are exploratory.

### Workflow

1. Take the 256 unlabeled COCO val2017 images in the [manifest](calibration.txt), center-crop to squares and resize to 518×518. Fit on CLS and 127 patches per image.
2. Quantize QKV, attention output and the two MLP projections across 12 Transformer blocks, totaling 48 matrices. Pair real inputs from the quantized student prefix with corresponding teacher outputs. At the attention and MLP outputs, use LayerScale to account for errors already present in the residual stream.
3. Full integer and quadratic ternary recipes form candidate grids from the original weights and continuous fits. Refine codes, scales and biases. At blocks 3, 6, 9 and 12, use ridge regression to match the teacher's four DPT 1×1 projection outputs from student features.
4. Direct `q3/q2/qtri` keep the original biases and DPT and skip residual correction. `spectral3` adapts spectral damping and block resets from Qronos. Reload the final packed files for evaluation. See [recipes.json](recipes.json).

### Usage

Run from this folder on Linux with Python 3.12, CUDA PyTorch and nvcc for full calibration. Obtain the [Small relative-depth weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) as `depth_anything_v2_vits.pth` and place [DA-2K.zip](https://huggingface.co/datasets/depth-anything/DA-2K) here. Prepare [COCO val2017.zip](https://cocodataset.org/#download). Keep both archives compressed.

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

The `.scores` files in `runs/` contain per-pair predictions. Use `full3_u8_s8.npz` for full INT3 and `full2.npz` for full INT2. Inference requires only the architecture and compressed file. Larger relative inverse depth means a closer point.
