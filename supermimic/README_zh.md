# SuperMimic · G1

[English](README.md) · **简体中文** · [G1 · Arm CPU 加速与复测](cpu/README_zh.md)

| 适配器 | 教师与动作 | 量化对象 | 指标 |
|---|---|---|---|
| [Vibed](vibed/README_zh.md) | zita-ch 独立复现，LAFAN1 | MLP 前九层 | 30 秒与 60 秒跟踪 |
| [Transformer](transformer/README_zh.md) | MetaCircle Joint Muon，BONES-SEED | 包括注意力的 17 个线性层 | 逐段完整跟踪 |

从对应目录单独安装。两者共享 `vibed/g1quant` 的位打包、求解器和回采代码。两套检查点不可互换。世界模型仅用于离线校准，始终保持冻结和浮点。结果仅限仿真。参见[上游与论文](../REFERENCES.md)。
