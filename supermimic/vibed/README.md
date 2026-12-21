# Extreme Quantization · SuperMimic Vibed

**English** · [简体中文](README_zh.md) · [All comparisons](results.csv) · [References](../../REFERENCES.md) · [G1 · Arm CPU acceleration and reproduction](../cpu/README.md)

**M5 replay of simulated inputs · no G1 hardware test.** INT3 G64 median per step was **489.29 → 124.38 μs** for continuous calls (3.93×) and **2.605 → 1.198 ms** after sleeping 20 ms before each call. See the [loader vs grouped SDOT comparison](../cpu/README.md) for Actor-only timings.

**Up to 16.7× smaller G1 Actor files**

For the 29-DoF G1, the ternary policy shrinks from **34.79 MiB to 2.09 MiB**. Across 40 motion files in simulation it achieves **98.83%** success over 60 seconds.

| Policy | Actor size | Ratio vs FP32 | 30 s success | 60 s success |
|---|---:|---:|---:|---:|
| FP teacher | 34.79 MiB | 1.0× | 100% | 100% |
| Qronos INT3 | 3.66 MiB | **9.5×** | 100% | 100% |
| Qronos INT2 | 2.56 MiB | **13.6×** | 99.04% | 97.40% |
| GeoD ternary | 2.09 MiB | **16.7×** | 99.34% | 98.83% |

Ratios divide the FP32 Actor file size by the [packed size](benchmarks/models.json), including scales, biases, normalization and the floating head. INT8 codes alone would take one quarter of the FP32 space. We did not run an INT8 benchmark. Our loader expands the weights to floating point at runtime.

We evaluated 10,240 starts at 30 s and 5,120 at 60 s in Isaac Lab / MuJoCo-Warp. No model received targeted recovery based on evaluation failures. See the [evaluation notes in Chinese](docs/evaluation.md).

## Direct Qronos comparisons

| Method G64 | 30 s success | 60 s success |
|---|---:|---:|
| Direct INT3 → Full INT3 | 99.98 → 100% | 99.94 → 100% |
| Direct INT2 → Full INT2 | 93.67 → 99.04% | 88.07 → 97.40% |
| Direct ternary → Full Qronos ternary | 0 → 94.80% | 0 → 88.89% |
| Full Qronos ternary → Full GeoD | 94.80 → 99.34% | 88.89 → 98.83% |

Direct Qronos fits nine layers once with bias correction on fixed physical teacher trajectories and keeps the teacher head. Both pipelines use 49,152 states per body fit. The full workflow also spends compute on a draft and final head calibration. The 40 files include 24 calibration files. The teacher has seen these motions. Results average two student passes at 30 s and one pass for the teacher and all 60 s runs. See [pass counts](results.csv). The direct ternary failure applies to these settings.

## Workflow

**Ask the teacher to demonstrate what to do in states the quantized policy actually visits.** Small action differences change future robot poses. We use a draft policy to collect those states.

![Three rollouts to fit a draft, the body and the final head.](docs/workflow_en.svg)

All three rollouts use one frozen world model. Each step advances the state given the current policy's action. The teacher stays frozen and provides supervision while the student controls the last two rollouts.

1. **Fit a draft.** The teacher tracks 24 calibration motions. Use its layer outputs to fit all 10 layers with Qronos. The GeoD variant starts from a ternary Qronos draft.
2. **Refit nine layers.** Give the teacher the same observation history and reference as the draft. Pair inputs from the quantized prefix with corresponding teacher outputs. Use Qronos for INT3 and INT2. Ternary options are Qronos and GeoD, a ternary optimizer we developed.
3. **Fit the action head.** Reattach the original floating head to the quantized body for another rollout. Match actual 256-dimensional student features with 29-dimensional teacher actions at each visited state. Solve for the final weights and bias by ridge regression.

**Deploy only the Actor.** It reads 10 frames of observation history and 10 future reference frames and predicts offsets for 29 joint targets.

### Storage

The first nine layers contain 9,101,312 matrix weights, **99.92%** of all linear matrix weights. G64 shares one FP16 scale per 64 input weights in an output row. The last group may be shorter.

- INT3 and INT2 store eight or four levels plus group zero points.
- Ternary stores five negative, zero or positive codes per byte.
- Biases, normalization and the final 29 × 256 matrix remain floating point.

## Quantize the teacher

Obtain a compatible joint checkpoint with `pi` and `wm`, 40 retargeted LAFAN1 CSV files under `data/lafan1_g1/`, and matching XML and meshes under `data/g1_description/`. The historical teacher came from a training image. Use a BF16-capable NVIDIA GPU with CUDA PyTorch and MuJoCo. GeoD additionally requires nvcc. We used Linux and an RTX 4090.

Use the pinned upstream reproduction for training if needed. Check the [input notes in Chinese](docs/inputs.md). **The 93-dimensional upstream example is incompatible with this 99-dimensional checkpoint.** The goal has 730 values per sample.

```bash
python -m pip install -e '.[sim]'
export CKPT=/path/to/compatible_checkpoint.pt
export DATA=/path/to/data
python -m g1quant check --checkpoint "$CKPT"
bash quantize.sh --checkpoint "$CKPT" --data "$DATA" --method all --out artifacts
```

Choose `int3`, `int2` or `geod` individually or use `all` for those three. Each NPZ has a JSON record with calibration timings, group counts, code statistics and SHA-256. Choose a fresh output directory for another run.

Use `--method qtri` separately for full ternary Qronos. The direct baseline collects teacher data in native MuJoCo on CPU and fits on GPU. To reuse physical rollouts, pass `--tape path.pt` containing `f, clip, length` vectors of length 4,096 and `obs[128,4096,99]` with start seed 710. Historical GPU tapes are external.

```bash
python plain.py --checkpoint "$CKPT" --data "$DATA" --out runs/plain
```

## Load an existing Actor

Install the base dependencies from this folder. For example, inspect the local INT3 archive.

```bash
python -m pip install -e .
python -m g1quant inspect artifacts/int3.npz
```

```python
import torch
from g1quant import load_actor

policy = load_actor("artifacts/int3.npz")
with torch.inference_mode():
    history = torch.zeros(1, 10, 99)
    goal = torch.zeros(1, 730)
    actions = policy(history, goal)
assert actions.shape == (1, 29)
```

Zeros only check the interface. Use real, ordered history and future reference frames. The outputs are scaled offsets, unsuitable as direct motor commands. Simulation only.

## Native MuJoCo check

```bash
python -m g1quant evaluate --actor artifacts/geod.npz --data "$DATA" \
    --seconds 60 --starts 8 --out runs/geod-60.csv
```

Use `--actor "$CKPT"` for the floating teacher or `--starts 1` for one start per motion file. Native results may differ from the [historical GPU evaluation](docs/evaluation.md).

## Tests

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

CPU tests cover bit packing, ternary codes, conditional rounding, head fitting and round trips with synthetic policies. GPU tests also cover the GeoD CUDA kernel.

## Sources and licenses

We adapted [Qronos](https://arxiv.org/abs/2505.11695) to [SuperMimic](https://github.com/HybridRobotics/supermimic) using [Chong Zhang's independent reproduction](https://github.com/zita-ch/supermimic_vibed/tree/a1508d42c9d1699a52e8233ab16d08c488441ab9). Original contributions use [MIT](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md). Models, data and robot assets have separate terms.
