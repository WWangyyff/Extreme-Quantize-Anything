# Extreme Quantize Anything

**English** · [简体中文](README_zh.md) · [Papers and upstream projects](REFERENCES.md)

**🤗 Hugging Face weights** · [Depth Anything V2 Small](https://huggingface.co/wwangyyff/depth-anything-v2-small-lowbit) · [Whisper Tiny](https://huggingface.co/wwangyyff/whisper-tiny-int3) · [Whisper Base](https://huggingface.co/wwangyyff/whisper-base-int3) · [Whisper Small](https://huggingface.co/wwangyyff/whisper-small-int3)

**How well can a model perform with INT3, INT2, or just three possible values per weight (−1, 0, +1)?**

Some models lose accuracy abruptly on the way from INT8 to INT4 or from INT4 to INT3. We want to understand which errors we can correct during quantization and which ones require a closer look at the task.

We built a post-training quantization (PTQ) workflow around [Qronos (ICLR 2026)](https://arxiv.org/abs/2505.11695) and adapted it to humanoid motion tracking, monocular depth estimation and speech recognition. We also tested GeoD, a ternary optimizer we developed.

This is an ongoing open-source project. With a single RTX 4090, we have tested models ranging from about 1.67 million to 240 million parameters. We ran direct comparisons but have yet to isolate the contribution of every step. We hope the code and measurements help you decide how low to go with your own models.

Next we plan to explore models where storage is a practical constraint, including large language models and larger image and video generators. We also plan to build low-bit inference kernels so that smaller models can run faster.

## Benchmark results

This repository includes quantization, packing, loading and evaluation code plus aggregate results. Obtain weights and datasets separately from the upstream projects.

| Model and guide | Full recipe | Teacher → packed file | Ratio | Teacher → quantized model |
|---|---|---:|---:|---|
| [SuperMimic Vibed](supermimic/vibed/README.md) | GeoD ternary G64 | 34.79 → 2.09 MiB | **16.7×** | 60 s success 100 → 98.83%, return 0.90582 → 0.83427 |
| [SuperMimic Transformer](supermimic/transformer/README.md) | INT3 G64 | 6.68 → 0.755 MB | **8.84×** | Clip success 99.444 → 99.429%, return 0.939025 → 0.936970 |
| [Depth Anything V2 Small](depth_anything_v2/README.md) | INT3 G32 | 99.22 → 12.84 MB | **7.73×** | DA-2K accuracy 95.16 → 94.29% |
| [Whisper Tiny](whisper/README.md) | INT3 G16 | 75.57 → 18.55 MB | **4.07×** | WER 7.50 / 16.49 → 8.31 / 18.55% |
| [Whisper Base](whisper/README.md) | INT3 G16 | 145.26 → 35.17 MB | **4.13×** | WER 4.99 / 11.85 → 5.58 / 12.34% |
| [Whisper Small](whisper/README.md) | INT3 G16 | 483.62 → 114.79 MB | **4.21×** | WER 3.37 / 7.48 → 3.39 / 7.71% |

Ratios compare actual file sizes, including scales, biases and floating-point layers. Robot results cover the Actor only. Whisper uses the official multilingual checkpoints. MB is decimal and MiB is binary. The loaders expand weights to floating point, so storage ratios do not measure inference speed or device memory savings. G64 shares quantization parameters across 64 input weights in one output row. Ternary weights use −1, 0 and +1 with floating-point biases.

## How much does the workflow improve on direct Qronos?

We hold the model, bit width and group size fixed in each comparison. Direct Qronos is our adaptation of [Qronos](https://arxiv.org/abs/2505.11695), with model-specific grids, damping and preprocessing. These comparisons measure the combined effect of each recipe.

| Metric | Recipe | Direct Qronos | Full workflow | Change (pp) |
|---|---|---:|---:|---:|
| [Vibed 60 s success ↑](supermimic/vibed/results.csv) | INT3 G64 | 99.94% | 100.00% | +0.06 |
| Vibed 60 s success ↑ | INT2 G64 | 88.07% | 97.40% | **+9.34** |
| Vibed 60 s success ↑ | Ternary G64, Qronos for both | 0.00% | 88.89% | **+88.89** |
| [DA-2K accuracy ↑](depth_anything_v2/results.csv) | INT3 G32, spectral damping baseline | 92.94% | 94.29% | +1.35 |
| DA-2K accuracy ↑ | INT2 G32 | 76.45% | 88.54% | **+12.09** |
| DA-2K accuracy ↑ | Ternary G32, quadratic objective | 68.42% | 82.79% | +14.36 |
| [Whisper Tiny WER ↓](whisper/results.csv) | INT3 G16 | 9.27 / 19.65 | 8.31 / 18.55 | −0.95 / −1.11 |
| Whisper Base WER ↓ | INT3 G16 | 5.60 / 13.53 | 5.58 / 12.34 | −0.03 / −1.19 |
| Whisper Small WER ↓ | INT3 G16 | 3.58 / 7.97 | 3.39 / 7.71 | −0.19 / −0.26 |

WER is word error rate (%) on LibriSpeech test-clean / test-other. Changes in percentage points use unrounded measurements.

**Comparing ternary optimizers**

Within the full workflow, switching from ternary Qronos to GeoD raises Vibed 60 s success from 88.89% to 98.83%. Across [12,949 Transformer clips](supermimic/transformer/results.csv), failures drop from 140 to 119 and mean normalized return rises from 0.882847 to 0.918259 at the same 451,524 bytes. We did not run direct Qronos for the Transformer. For depth, the quadratic ternary solver scores 82.79% versus 81.00% for GeoD.

## From floating-point teacher to packed model

```mermaid
flowchart LR
  D[Calibration inputs] --> T[Frozen floating-point teacher]
  D --> S[Student under quantization]
  T -->|Targets for the same inputs| Q[Fit each low-bit layer]
  S -->|Activations from quantized layers| Q
  Q --> A[Calibrate floating-point layers on student features]
  T -->|Actions, features or logit gaps| A
  A --> P[Pack and reload]
  P --> E[Evaluate on the task]
```

| Model | Calibration data | Teacher supervision | Final calibration |
|---|---|---|---|
| SuperMimic | Fit a draft on teacher rollouts in a frozen world model. Let the draft take control and collect new states to refit the body. | Layer outputs and actions at the same robot states | Run the quantized body a third time and fit the floating action head by ridge regression. The world model stays offline. |
| Depth | 256 unlabeled COCO images with 128 tokens each | Match features at the same positions and correct residual errors through LayerScale | Fit the four DPT input projections in closed form using student features from blocks 3, 6, 9 and 12. |
| Whisper | 512 dev-clean utterances with teacher-generated transcripts and shared prefixes | Match encoder and decoder activations, correct residual errors and calibrate the tied vocabulary | Fit the final LayerNorm in closed form using relative logits for each model's top four candidates. |

Quantization uses no gradient training. The full workflow takes additional calibration work. Each model folder documents its solvers, recipes, dependencies and commands.

### Evaluation limits

- Vibed evaluates 40 clips including 24 calibration clips. The Transformer reserves a random 10% of BONES-SEED G1 IDs for evaluation, with no overlap during calibration. The teacher may have seen those clips. Neither model used targeted recovery on failures. Historical GPU simulation results can differ from native CPU checks.
- Depth uses 2,068 pixel pairs from 1,033 images. We inspected the benchmark repeatedly during development, so treat these comparisons as exploratory.
- Whisper uses both complete English test sets. G64 used different damping strengths and the direct Small baseline produced repeated insertions. See [all G16 and G64 results](whisper/README.md). The G16 comparisons above use matched damping.

## Getting started

Choose a model folder and install its dependencies in a separate environment. We recommend Linux, Python 3.12 and CUDA PyTorch. Full discrete optimization requires nvcc. Each guide links to the upstream inputs.

```bash
cd depth_anything_v2
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --help
```

Run `python -m unittest discover -s tests` from the repository root to check result calculations without a GPU or model weights. Original contributions use [MIT](LICENSE). See [references](REFERENCES.md) and [third-party notices](supermimic/vibed/THIRD_PARTY_NOTICES.md).
