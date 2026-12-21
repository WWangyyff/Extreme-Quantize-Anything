# SuperMimic Transformer · Joint Muon G1

**English** · [简体中文](README_zh.md) · [Results CSV](results.csv) · [References](../../REFERENCES.md) · [G1 · Arm CPU acceleration and reproduction](../cpu/README.md)

### INT3 G64

[**Watch FP32 vs INT3 in simulation**](https://wwangyyff.github.io/Extreme-Quantize-Anything/?lang=en#transformer) · [**Download INT3 G64 weights**](https://wwangyyff.github.io/Extreme-Quantize-Anything/downloads/supermimic-g1-bones-int3-g64.zip) · [ZIP](../../docs/downloads/supermimic-g1-bones-int3-g64.zip)

Across 12,949 simulated G1 clips from BONES-SEED, the Actor shrank from **6.679 MB to 0.755 MB (8.84×)**. Mean normalized return went from 0.939025 to 0.936970 and clip success from 99.444% to **99.429%**. No hardware tests.

**99.78% return retention** is the ratio of the INT3 mean normalized return to the teacher mean. Each clip counts equally and steps after early termination earn zero.

From this directory, follow the setup below through `python prepare_sources.py "$META" "$UNI"`. The Actor check needs no GPU, teacher checkpoint or motion library. Set `GIT_LFS_SKIP_SMUDGE=1` to skip large files when cloning. Extract the bundled package separately and test the forward pass on CPU.

```bash
python -m zipfile -e ../../docs/downloads/supermimic-g1-bones-int3-g64.zip runs/bones-int3
PYTHONPATH=external python - <<'PY'
import hashlib
from pathlib import Path
import torch
from jbase import load_actor

path = Path("runs/bones-int3/int3.npz")
assert hashlib.sha256(path.read_bytes()).hexdigest() == "02f54a1f8d16f164a3ca7fd3e708f672646891959c43b451c5436e4af0c2f770"
actor = load_actor(path)
with torch.inference_mode():
    action = actor(torch.zeros(1, 10, 99), torch.zeros(1, 730))
assert action.shape == (1, 29) and torch.isfinite(action).all()
print(action.shape)
PY
```

Keep `int3.npz` (755,442 bytes) beside `int3.json`. The loader expands weights to floating point. This modified MetaCircle AI Joint Muon Actor uses quantization, rollout calibration and an action-head refit. Apache-2.0 LICENSE and upstream NOTICE are included. Training data includes Motion Data by [Bones Studio](https://bones.studio/). Respect the [BONES terms](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md), including restrictions on high-risk use and competing datasets.

### Evaluation

**M5 replay of simulated inputs · no G1 hardware test.** INT3 G64 median per step was **209.33 → 86.08 μs** for continuous calls (2.43×) and **2.284 → 0.737 ms** after sleeping 20 ms before each call. See the [loader vs grouped SDOT comparison](../cpu/README.md) for Actor-only timings. Timing uses the LAFAN1-calibrated policy. The task results below use separate BONES-SEED weights.

We use `pi` at iteration 1,600 from [MetaCircle AI's Joint Muon record of 2026-11-26](https://github.com/MetaCircleAI/supermimic-speedrun/tree/d5a951904b001d3ab948fd5cb32b318dc69f6336/records/2026-11-26_joint_muon) with [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic/tree/d78a5e2bc26ee26c3a94ae10418b7fb9018836ee) environment definitions. All compressed rows use the full workflow. We ran neither static Qronos nor targeted recovery here.

| Method G64 | Actor bytes | Ratio | Failures / 12,949 | Success ↑ | Calibration and packing (s) |
|---|---:|---:|---:|---:|---:|
| FP32 | 6,678,564 | 1× | 72 | 99.444% | — |
| INT3 | 755,442 | 8.84× | 74 | 99.429% | 4.91 |
| INT2 | 545,298 | 12.25× | 91 | 99.297% | 4.87 |
| Qronos ternary | 451,524 | 14.79× | 140 | 98.919% | 4.81 |
| GeoD ternary | 451,524 | 14.79× | 119 | 99.081% | 6.77 |

At the same file size, GeoD, a ternary optimizer we developed, produces 21 fewer failures than full ternary Qronos. Times on an RTX 4090 cover teacher rollout through packing. The CSV lists initialization, first CUDA compilation and physical evaluation separately.

### Calibration and evaluation

1. Sort the 129,487 public clip IDs and draw 12,949 without replacement using PCG64 seed 0. Among the other 116,538 clips, keep lengths over 138 frames. Draw 4,096 windows per seed (0 and 710). The original run used 8,025 distinct calibration IDs with no evaluation overlap. Teacher exposure is possible and the split does not separate performers or motion families.
2. Run 128 steps in parallel in the frozen world model. Fit a Qronos draft on teacher trajectories. Roll out the draft and pair each layer's actual input with the same-state teacher output. Use 49,152 states per fit. G64 covers 1,655,040 of 1,665,181 parameters across 17 matrices, including eight bias-free attention projections.
3. Roll out the quantized body again. Regress 29-dimensional teacher actions on 192-dimensional student features for a floating action head. Deploy the Actor alone.
4. Historical runs used Vibed's Isaac Lab / Newton / MuJoCo-Warp stack and Uni-SuperMimic kinematics and rewards. Track each clip from the first frame until termination or completion. The measurements use a subset of a locally rebuilt G1 library and are separate from the official full-library leaderboard.

### Setup and execution

Use a separate Python 3.12 environment here with CUDA PyTorch and BF16 support. GeoD requires nvcc. The editable sibling package supplies shared code only. No Vibed weights or motions are needed. Keep the two pinned checkouts outside this repository. The helper verifies SHA-256 for nine files. Ensure the joint checkpoint contains the full weights rather than a Git LFS pointer.

```bash
python -m pip install -r requirements.txt
export META=/path/to/supermimic-speedrun
export UNI=/path/to/Uni-SuperMimic
git clone https://github.com/MetaCircleAI/supermimic-speedrun.git "$META"
git -C "$META" checkout d5a951904b001d3ab948fd5cb32b318dc69f6336
git clone https://github.com/Motphys/Uni-SuperMimic.git "$UNI"
git -C "$UNI" checkout d78a5e2bc26ee26c3a94ae10418b7fb9018836ee
python prepare_sources.py "$META" "$UNI"
REC="$META/records/2026-11-26_joint_muon/original"
ln -s "$REC/ckpt_001600.pt" joint.pt
python run.py check
python split/create_split.py "$REC/eval/001600.json"
```

Place matching assets at `data/g1_description/g1_29dof.xml` and `data/g1_description/meshes/`. Obtain the licensed G1 archive from [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed). The converter resamples from 120 to 50 Hz, keeps the selected inventory and caches clips in `clips/`. Choose one command below depending on whether you already have the full compact library.

```bash
python build_library.py /path/to/g1.tar.gz "$UNI" --workers 4
# Alternative with library/bones_seed_compact.pt already present
python split/materialize.py library/bones_seed_compact.pt
```

```bash
python run.py quantize int3
python run.py check int3
python run.py cpu-check int3 --limit 8
```

Other options are `int2`, `qtri` and `geod`. Keep `runs/<method>.npz` with the matching JSON containing the architecture and run statistics. `jbase.load_actor` reads the pair independently of the teacher. File sizes cover the parameter archive. Use `cpu-check fp` for the teacher. Native MuJoCo checks can differ from GPU measurements. The [GPU loop](evaluate_warp.py) requires an initialized 4,096-lane TrackingSim, Warp and the historical runtime. The simulation launcher is external.
