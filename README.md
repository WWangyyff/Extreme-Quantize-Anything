# Extreme Quantize Anything

**English** · [简体中文](README_zh.md) · [Interactive demos](docs/README.md) · [Weights](#model-weights) · [Results](#benchmark-results) · [Agent skill](#use-the-agent-skill) · [References](REFERENCES.md)

**How small can a model get before it stops doing its job?** We compress humanoid controllers, depth estimators and speech models to INT3, INT2 or ternary weights, reload the files and check what the models actually do.

## SuperMimic Transformer · 99.78% of teacher return in 0.755 MB

[**Watch FP32 vs INT3 in simulation**](https://wwangyyff.github.io/Extreme-Quantize-Anything/?lang=en#transformer) · [**Download INT3 G64 weights**](https://wwangyyff.github.io/Extreme-Quantize-Anything/downloads/supermimic-g1-bones-int3-g64.zip) · [Loading guide](supermimic/transformer/README.md)

Across 12,949 simulated G1 clips from BONES-SEED, the Actor shrank from **6.679 MB to 0.755 MB (8.84×)**. Mean normalized return went from 0.939025 to 0.936970 and clip success from 99.444% to **99.429%**. No hardware tests.

## Can a 2.09 MiB policy dance?

![Four independently controlled G1 robots in MuJoCo, from left to right FP32, INT3, INT2 and ternary](docs/media/motion.webp)

The [SuperMimic Vibed](supermimic/vibed/README.md) Actor shrank from **34.79 MiB to 2.09 MiB**, a **16.7×** reduction. Each policy controls its own G1 in MuJoCo simulation. No robot hardware was tested. In a separate 60-second tracking benchmark, completion went from 100% to **98.83%**. Try “Failed recovery” in the interactive replay to see where the ternary policy loses balance.

> **Try it offline**　[Download the repository ZIP](https://github.com/WWangyyff/Extreme-Quantize-Anything/archive/refs/heads/main.zip), unzip it and open `docs/index.html` in your browser. All four demos work without a GPU, Python or model downloads. [Controls and sources](docs/README.md)

## Which details disappear first?

![Input photos followed by FP32, INT3, INT2 and ternary depth maps from Depth Anything V2 Small](docs/media/depth.webp)

Look at the sign on the left in the second row and the cat's tail in the third. All four maps of a photo use the same color scale. Brighter means closer. [Depth Anything V2 Small](depth_anything_v2/README.md) fits in **12.84 MB** at INT3 with **94.29%** DA-2K pair accuracy. Drag the divider, hide the labels for a blind test or [compare your own photo on CPU](docs/README.md#your-own-photo).

## Which word did Whisper miss?

> **FP32 / INT3 G16**　I haven't had a chance **yet** to tell you what a jolly little place I think this is.<br>
> **INT3 G64**　I haven't had a chance to tell you what a jolly little place I think this is.

These [Whisper Tiny](whisper/README.md) transcripts come from the same LibriSpeech clip. The interactive demo also includes a pronoun change, a title only the smaller file got right, and a perfect match across all three models. See below for full test-set word error rates.

### Model weights

**GitHub** · [SuperMimic Transformer · BONES-SEED INT3 G64](https://wwangyyff.github.io/Extreme-Quantize-Anything/downloads/supermimic-g1-bones-int3-g64.zip) · [Apache-2.0](supermimic/transformer/README.md#int3-g64)

**🤗 Hugging Face** · [Depth Anything V2 Small](https://huggingface.co/wwangyyff/depth-anything-v2-small-lowbit) · [Whisper Tiny](https://huggingface.co/wwangyyff/whisper-tiny-int3) · [Whisper Base](https://huggingface.co/wwangyyff/whisper-base-int3) · [Whisper Small](https://huggingface.co/wwangyyff/whisper-small-int3)

## Quantization approach

We start from [Qronos (ICLR 2026)](https://arxiv.org/abs/2505.11695), calibrate with the quantized model's own intermediate features and adjust selected floating-point layers. We also tested GeoD, a ternary optimizer we developed. Most PTQ runs used one RTX 4090 on models with 1.67M to 240M parameters. The [workflow](#from-floating-point-teacher-to-packed-model) explains each task's supervision and evaluation limits.

## Use the agent skill

The [`agent/` directory](agent/) contains a [PTQ research skill](agent/extreme-quantize-anything/SKILL.md) for adapting a new model or diagnosing a failed run. It separates published results, historical experiments and untested explanations. Start with the [closed-loop failures](agent/extreme-quantize-anything/references/rollouts.md) or the [run record](agent/extreme-quantize-anything/references/record.md).

Open this checkout in a coding agent and paste any prompt below. The first two need no GPU, weights or installation.

> I have a 13 MB file budget and need at least 94% DA-2K accuracy. Read `depth_anything_v2/results.csv`, list the options that fit and explain why INT2 takes more space than INT3. Use existing results only.

> Read `agent/extreme-quantize-anything/SKILL.md` and `whisper/results.csv`. Explain why Whisper Small INT3 G64 WER exceeded 100%. Separate observations from hypotheses and propose the cheapest matched comparison. Do not run experiments.

> Follow `agent/extreme-quantize-anything/SKILL.md` to quantize my model in `./my_model` to INT3 on one RTX 4090 within two hours. Compare the teacher and direct Qronos on development data. Aim for at most one percentage point of accuracy loss. Reload the best packed file, evaluate once on the held-out set and report bytes, quality and failures.

For reuse in Codex, optionally copy the entire `agent/extreme-quantize-anything/` folder into `~/.codex/skills/` and invoke `$extreme-quantize-anything` in a new session. Keep the checkout available for the model code and CSVs. Each model still uses its own environment.

## Low-bit CPU inference

Start with the same INT3 archive and record the existing loader's speed and outputs. Select kernels by workload, then check free transcription or closed-loop simulation. The following **Apple M5 CPU** timings exclude loading. Speech reports mean time per clip and policies report median step latency over continuous calls replaying MuJoCo inputs on M5. No G1 hardware was tested.

| Model | Runtime path | Baseline → optimized | Speedup | Additional check |
|---|---|---:|---:|---|
| [Whisper Tiny G64](whisper/cpu/README.md) | V3 float encoder → W8A8 on load | 50.44 → 44.11 ms | 1.14× | 256 clips, WER 13.35 → 13.21% |
| [SuperMimic Vibed INT3 G64](supermimic/cpu/README.md) | PyTorch expansion → grouped SDOT | 489.29 → 124.38 μs | 3.93× | Spaced calls 2.605 → 1.198 ms |
| [SuperMimic Transformer INT3 G64](supermimic/cpu/README.md) | PyTorch expansion → grouped SDOT | 209.33 → 86.08 μs | 2.43× | Spaced calls 2.284 → 0.737 ms |
| [Depth V2 Small INT3 G32](depth_anything_v2/cpu/README.md) | PyTorch expansion → SME FP32 | 399.05 → 169.80 ms | 2.35× | DA-2K 94.29 → 94.29% |

- **Whisper** reuses encoder weights across tiles. Direct grouped W3A8 raised G64 latency to 54.67 ms. Converting encoder linear maps and cross-attention K/V to per-channel INT8 at load reduces intermediate conversions. Token decoding keeps INT3 and two NEON dots. The WER change falls within sample uncertainty.
- **SuperMimic** uses Arm NEON dot products for small batches. Keep the three-bit codebook and group scales, expanding centered codes to bytes on load. Optional kernels read packed codes or add a second activation residual to reduce action error. This panel uses LAFAN1 calibration and native MuJoCo. Transformer weights differ from the BONES-SEED table below. G1 hardware remains untested. [Offline probes](supermimic/cpu/paced.csv) sleeping 20 ms before each call showed substantially higher latency than continuous calls.
- **Depth V2** tiles attention and fuses residual and depth-head operations on the same INT3 file. Timings include preprocessing and output interpolation, taking the median of three round means over 24 images. Correctness matched on all 2,068 pairs. Rounding linear layers to W8A8 took 153.68 ms at 93.67% accuracy. This is a further 1.10× over optimized FP32. Depth timings were measured on AC power.

> Read the [agent acceleration guide](agent/extreme-quantize-anything/references/acceleration.md). Check my CPU features and input shapes. Compare the same INT3 file under continuous calls and realistic request spacing. Report median, P95, resident arrays, task drift and failed alternatives.

## Benchmark results

This repository includes quantization, packing, loading and evaluation code plus aggregate results. The BONES-SEED INT3 G1 Transformer is included. Obtain teachers and datasets from the upstream projects.

| Model and guide | Full recipe | Teacher → packed file | Ratio | Teacher → quantized model |
|---|---|---:|---:|---|
| [SuperMimic Vibed](supermimic/vibed/README.md) | GeoD ternary G64 | 34.79 → 2.09 MiB | **16.7×** | 60 s success 100 → 98.83% |
| [SuperMimic Transformer](supermimic/transformer/README.md) | INT3 G64 | 6.68 → 0.755 MB | **8.84×** | Clip success 99.444 → 99.429% |
| [Depth Anything V2 Small](depth_anything_v2/README.md) | INT3 G32 | 99.22 → 12.84 MB | **7.73×** | DA-2K accuracy 95.16 → 94.29% |
| [Whisper Tiny](whisper/README.md) | INT3 G16 | 75.57 → 18.55 MB | **4.07×** | WER 7.50 / 16.49 → 8.31 / 18.55% |
| [Whisper Base](whisper/README.md) | INT3 G16 | 145.26 → 35.17 MB | **4.13×** | WER 4.99 / 11.85 → 5.58 / 12.34% |
| [Whisper Small](whisper/README.md) | INT3 G16 | 483.62 → 114.79 MB | **4.21×** | WER 3.37 / 7.48 → 3.39 / 7.71% |

Ratios compare actual file sizes, including scales, biases and floating-point layers. Robot results cover the Actor only. Whisper uses the official multilingual checkpoints. MB is decimal and MiB is binary. The original evaluation loaders expand weights to floating point, so storage ratios do not measure inference speed or device memory savings. G64 shares quantization parameters across 64 input weights in one output row. Ternary weights use −1, 0 and +1 with floating-point biases.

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

Within the full workflow, switching from ternary Qronos to GeoD raises Vibed 60 s success from 88.89% to 98.83%. Across [12,949 Transformer clips](supermimic/transformer/results.csv), failures drop from 140 to 119 at the same 451,524 bytes. We did not run direct Qronos for the Transformer. For depth, the quadratic ternary solver scores 82.79% versus 81.00% for GeoD.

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
