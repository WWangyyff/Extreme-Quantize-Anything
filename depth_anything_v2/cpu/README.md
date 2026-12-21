# Depth Anything V2 Small · M5 CPU inference

**English** · [简体中文](README_zh.md) · [Latency and accuracy](results.csv) · [Trials](trials.csv) · [PTQ workflow](../README.md)

**Start with `float`.** Load the same 12.84 MB INT3 G32 file, expand it once to FP32 and use the M5 SME matrix instructions. Time per image fell from 399.05 to 169.80 ms, a 2.35× speedup over the existing loader. On DA-2K, all 2,068 pairs had the same correctness as with the original loader. Try `sdpa` if you prefer to skip compilation.

| Path | Computation | Total ms | Model ms | Total P95 ms | vs loader | Correct / 2,068 |
|---|---|---:|---:|---:|---:|---:|
| teacher | Floating teacher | 399.82 | 385.96 | 489.80 | 1.00× | — |
| torch | INT3 expanded to FP32 | 399.05 | 385.41 | 495.92 | 1.00× | 1950 (94.29%) |
| sdpa | PyTorch SDPA only | 273.96 | 260.50 | 332.36 | 1.46× | — |
| float | SME FP32 | 169.80 | 155.88 | 213.44 | 2.35× | 1950 (94.29%) |
| row | SME W8A8 + FP32 | 153.68 | 139.97 | 191.21 | 2.60× | 1937 (93.67%) |

**Choosing a runtime**

- Against the optimized `float` path, `row` saves another 16.13 ms per image, a further 1.10× speedup. Prefer `float` to preserve the observed ranking accuracy.
- `float` and `row` share tiled attention, residual fusion and the depth head. Only `row` rounds the 48 linear weights again to INT8 per output channel and quantizes activations dynamically per token. ViT block parameter arrays occupy 85.21 and 21.68 MB respectively. These exclude the head, scratch space, load peak and other process memory.
- Against the original loader, `row` gained 4 pairs and lost 17. Accuracy changed by -0.63 percentage points. The 95% interval from 10,000 paired bootstrap resamples by image was [-1.07, -0.20] points. This captures image sampling variation only.
- A separate check on the 24 timing images divided the L2 norm of the difference map by the norm of the loader's map. Median and worst drift were 3.80e−7 / 1.65e−6 for `sdpa`, 4.53e−7 / 1.98e−6 for `float` and 1.18% / 10.53% for `row`. These measure drift from the original INT3 output. Sparse comparisons can miss dense changes, and none of these figures measures absolute distance accuracy.

## Implementation

1. Preserve aspect ratio with a 518-pixel short side and dimensions rounded to multiples of 14. Keep CLS and mask padded keys. ViT-S and Whisper Tiny both use width 384 and six 64-dimensional heads, so they share [SME primitives](../../whisper/cpu/integer.cpp). Process 64 queries at a time to avoid writing a full attention matrix per head.
2. In the [ViT backend](depth.cpp), combine the residual, LayerScale, normalization and packing for the next projection. Read features at blocks 3, 6, 9 and 12, retaining the final normalization and DPT projections.
3. Stream 32 adjacent pixels for stride-one 3×3 DPT convolutions, padding the borders with zeros. Fuse the final convolution, ReLU and 1×1 projection to skip a full-resolution 32-channel intermediate. The head stays FP32. Resolution and PTQ are unchanged.

## Run locally

Use a dedicated Python environment in this folder. Download [INT3 G32](https://huggingface.co/wwangyyff/depth-anything-v2-small-lowbit) to the parent folder. Skip cloning if upstream is already there. The first four lines work without SME. The rest were tested only on Apple M5 with macOS 26.5.2, Apple clang 21 and Python 3.13.13. They require 512-bit SME streaming mode and Apple dispatch. Build locally and keep the Whisper C++ sources in the checkout. No Whisper Python dependencies are needed. Batch size is one, with at most 16,384 tokens including CLS.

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

`check.py` checks 63 convolution boundaries, four INT8 projection shapes, four feature taps and the final map at five sizes. The NPY stores relative inverse depth at the original resolution. Larger values indicate closer points.

## Reproduce the measurements

Obtain DA-2K and the floating teacher as described in the [parent guide](../README.md). Run these commands sequentially in the same shell. Summaries go to `runs/summary/`. SHA-256 of the INT3 file was `891c982ed8fe4b558fd2577808386d3bf38da2e3ce4d463128b615caa13b026e`.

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

Time starts with decoded BGR and ends at the original-resolution map. This includes preprocessing, forward and output interpolation. It excludes loading, compilation, decoding and saving. PyTorch used eight threads, OpenCV one and native kernels up to ten parallel tasks. Speedups include differences in scheduling. Seed 2301 selects two warmups and the same 24 images for three rounds with shuffled image and engine order. We report the median of round means and pooled P95 across 72 calls per engine.

Accuracy runs separately on all 1,033 images and 2,068 pairs. Ties count as errors. Dashes mark paths without a fresh full accuracy run. DA-2K was viewed repeatedly in development. This is an engineering check. All paths run on CPU without Metal, MPS or CUDA.

Rerun on M5 with AC power connected and the battery charging. CPU frequency was not locked. Latency can vary with system load and temperature.
