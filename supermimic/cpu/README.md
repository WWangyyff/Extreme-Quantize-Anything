# SuperMimic on Arm CPUs

**English** · [简体中文](README_zh.md) · [Results and checkpoint hashes](results.csv) · [Nine trials](trials.csv) · [Spaced calls](paced.csv) · [Model sources](../../REFERENCES.md)

Single-threaded C++ and NEON SDOT on Apple M5 for two G1 actors. Both keep the original INT3 G64 file and the floating 29-dimensional action head. The world model stays offline. Evaluation covers replay and simulation only. No robot tests.

## Choosing a path

- **Start with residual for Vibed**. The median cost over group is about 12 microseconds, with about 123× lower action RMSE. Choose group for minimum continuous-call latency.
- **Start with group for Transformer**. It preserves the original grouped weights and takes about 86 microseconds per step. Row runs faster with another weight rounding step. Residual minimizes action error among the integer paths with more compute and a higher tail.
- **Try packed under memory pressure**. It matches group actions and roughly halves the resident arrays. Unpacking on every call consumes part of the bandwidth savings.

## M5 latency on simulated inputs · no G1 hardware test

| Actor | Path | Median μs | P95 μs | vs loader | Arrays MB | Action RMSE | Passes |
|---|---|---:|---:|---:|---:|---:|---:|
| Vibed | torch | 489.29 | 526.34 | 1.00× | — | 0 | 40/40 |
| Vibed | dense | 537.83 | 581.84 | 0.91× | 36.47 | 6.45e-07 | 40/40 |
| Vibed | group | 124.38 | 133.34 | 3.93× | 9.83 | 0.0165 | 40/40 |
| Vibed | row | 132.96 | 142.46 | 3.68× | 9.28 | 0.0314 | 40/40 |
| Vibed | packed | 180.42 | 190.25 | 2.71× | 4.66 | 0.0165 | 40/40 |
| Vibed | residual | 136.71 | 146.51 | 3.58× | 9.83 | 0.000134 | 40/40 |
| Vibed | teacher | 487.29 | 527.55 | 1.00× | — | 0.0752 | 40/40 |
| Transformer | torch | 209.33 | 218.85 | 1.00× | — | 0 | 32/40 |
| Transformer | dense | 236.21 | 253.40 | 0.89× | 6.69 | 1.74e-06 | 32/40 |
| Transformer | group | 86.08 | 106.35 | 2.43× | 1.84 | 0.00876 | 32/40 |
| Transformer | row | 76.12 | 89.96 | 2.75× | 1.76 | 0.0145 | 32/40 |
| Transformer | packed | 108.00 | 120.90 | 1.94× | 0.90 | 0.00876 | 32/40 |
| Transformer | residual | 131.25 | 141.44 | 1.59× | 1.84 | 6.77e-05 | 32/40 |
| Transformer | teacher | 208.50 | 216.40 | 1.00× | — | 0.0887 | 32/40 |

**Timing.** Apple M5, macOS, Apple Clang 21, Python 3.12, PyTorch 2.7.1 with one thread. Record live inputs at steps 0, 10, 30 and 70 of the original loader's closed loop. This yields 160 and 159 states respectively. Run one state at a time. Shuffle engine and state order in each of 9 trials with 32 warmups per block. Time from ready history and goal to 29 actions including Python calls and native input checks. Exclude loading, observation construction, simulation and communications. Each path receives its native CPU tensor or NumPy array. A second two-round probe sleeps for 20 ms before every call and times the call only. Scheduling, frequency, caches and background load can affect latency. Decimal MB counts only arrays retained by the native instance including scales, auxiliary data and pointers. Stack, loading temporaries and process peak are excluded.

**Behavior.** Action RMSE uses raw policy units relative to torch, including for the original teacher. Native MuJoCo 3.3.7 runs the first listed 30-second start in each of 40 LAFAN1 G1 files. Each policy consumes its own subsequent observations, up to 1,500 steps of four 5 ms physics substeps. No pass became a failure and no failure became a pass versus the loader. Failure times can still change. This single panel has no independent holdout or multiple seeds and cannot establish equivalence.

Vibed matches the 99-observation manifest. Transformer uses the **LAFAN1-calibrated** variant of the same network. Its hash differs from the BONES-SEED-calibrated artifact in the main table. The teacher also failed eight starts here. Keep this latency comparison separate from the BONES-SEED success rate.

## Spaced calls

Sleep 20 ms before every call and exclude the sleep from timing. Run two rounds per engine. These are offline calls without robot sensing or communication. The same kernel behaves differently across cadences. Core placement, clocks and cache effects remain unisolated.

| Actor | Path | Median ms | P95 ms | P99 ms |
|---|---|---:|---:|---:|
| Vibed | torch | 2.605 | 3.107 | 3.445 |
| Vibed | group | 1.198 | 1.462 | 1.766 |
| Vibed | residual | 1.234 | 1.503 | 1.816 |
| Vibed | packed | 1.185 | 1.351 | 1.438 |
| Vibed | row | 1.140 | 1.421 | 1.754 |
| Transformer | torch | 2.284 | 2.587 | 2.791 |
| Transformer | group | 0.737 | 0.887 | 0.981 |
| Transformer | residual | 0.983 | 1.124 | 1.242 |
| Transformer | packed | 0.894 | 0.989 | 1.084 |
| Transformer | row | 0.672 | 0.818 | 0.962 |

## Kernels

- teacher uses the original floating checkpoint. torch expands the INT3 file into FP32 for the existing PyTorch forward pass. dense runs native FP32 on those same weights to check framework, layout and fusion effects.
- group subtracts the zero point on load and packs one centered code per byte with the original group scales. Use one dynamic INT8 activation scale per 64 inputs, accumulate SDOT into INT32, then rescale each group. packed stores the same codes in three-bit planes, unpacks during the dot product and corrects zero points with the activation sum.
- residual keeps the group weights. Map activations by group peak to ±16,129 and represent each integer as 128h + l. Combine two INT8 dot products in INT32. Effective activation precision exceeds INT8. Whisper encoder split instead decomposes the weights.
- row requantizes weights to INT8 per output channel at load time and inputs to INT8 per vector. Biases, normalization, nonlinearities, attention scores and action heads stay floating. Vibed processes one vector per step. Transformer splits each 10-token stream into two tiles, reusing weights across five positions. R/H use distinct parameters. Joint attention concatenates R then H, readout H then R.

## Run

Use NumPy and a C++17 compiler supporting Armv8.2-A + DotProd. On Linux the loader checks [HWCAP_ASIMDDP](https://docs.kernel.org/arch/arm64/elf_hwcaps.html). Use the original loader if absent. No Apple SME, Accelerate, Metal or CUDA. Check the [G1 configuration](https://www.unitree.com/cn/g1/) and [Orin module](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/). Linux and Orin builds and performance are unverified. Rebuild on target and replay offline first.

```bash
python -m pip install -r requirements.txt
sh build.sh
python check.py
```

Run from this directory with Python 3.10 or later. The check covers 130 native projections including partial groups. Use your licensed INT3 G64 artifacts. Transformer also needs the matching sibling JSON with spec. Match history, goal order, units, default pose and action scaling to the corresponding environment. This example only computes actions offline.

```python
import numpy as np
from arm_actor import ArmActor

actor = ArmActor("artifacts/vibed.npz", "vibed", "residual")
with np.load("runs/vibed.npz", allow_pickle=False) as replay:
    action = actor.batch(replay["h"][:1].copy(), replay["g"][:1].copy())
print(action.shape)  # (1, 29)
```

Offline replay needs only NumPy and a previously captured input cache. Transfer inputs privately between authorized devices. The keys h and g hold contiguous FP32 arrays of shape [B,10,99] and [B,730]. The batch API processes one sample at a time.

### Reproduce from simulation

Prepare the G1 assets and LAFAN1 via [Vibed](../vibed/README.md) and the external sources via [Transformer](../transformer/README.md). Use the simulation dependencies here. DATA contains g1_description and lafan1_g1. V and J point to the INT3 files. VF and JF point to the Vibed teacher and Joint Muon joint checkpoint. Omit teacher and both teacher flags if unavailable. Keep captured states private under runs. See the results for artifact hashes. Supply your own models and motion files.

```bash
python -m pip install -r ../transformer/requirements.txt
EXT=../transformer/external
python replay.py --data "$DATA" --external "$EXT" --out runs --steps 1500 \
  --vibed "$V" --transformer "$J" --vibed-teacher "$VF" --transformer-teacher "$JF" \
  --engines torch group residual row packed dense teacher
python bench.py --external "$EXT" --out runs --rounds 9 \
  --vibed "$V" --transformer "$J" --vibed-teacher "$VF" --transformer-teacher "$JF"
python paced.py vibed "$V" runs/vibed.npz --csv runs/vibed_paced.csv \
  --engines torch group residual packed row dense
python paced.py transformer "$J" runs/transformer.npz --csv runs/transformer_paced.csv \
  --engines torch group residual packed row dense
```
For a NumPy-only device probe, omit --engines and its values to time just the five native implementations.
