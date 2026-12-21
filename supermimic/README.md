# SuperMimic · G1

**English** · [简体中文](README_zh.md) · [G1 · Arm CPU acceleration and reproduction](cpu/README.md)

| Adapter | Teacher and motions | Quantized layers | Evaluation |
|---|---|---|---|
| [Vibed](vibed/README.md) | zita-ch's independent reproduction, LAFAN1 | First nine MLP layers | 30 s and 60 s tracking |
| [Transformer](transformer/README.md) | MetaCircle Joint Muon, BONES-SEED | 17 linear layers including attention | Full clips |

Install from the chosen directory. Both adapters use packing, solvers and rollouts from `vibed/g1quant`. The checkpoints are incompatible. The frozen floating-point world model stays offline for calibration. Simulation results only. See [references](../REFERENCES.md).
