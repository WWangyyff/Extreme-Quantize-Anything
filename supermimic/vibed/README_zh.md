# 极致量化 · SuperMimic Vibed

[English](README.md) · **简体中文** · [全部对照](results.csv) · [上游与论文](../../REFERENCES.md)

**SuperMimic G1 · Actor 文件最高压缩 16.7×**

把 29 自由度 G1 的浮点控制策略从 **34.79 MiB 压到 2.09 MiB**。在 40 个动作文件的物理仿真中，三值策略的 60 秒跟踪成功率为 **98.83%**，保留了教师 **92.10%** 的归一化回报。若优先考虑动作质量，INT3 版保留了 **99.33%** 的回报。

| 策略 | Actor 文件 | 相对 FP32 压缩倍数 | 30 秒成功率 | 60 秒成功率 | 60 秒归一化回报 | 回报保留率 |
|---|---:|---:|---:|---:|---:|---:|
| 浮点教师 | 34.79 MiB | 1.0× | 100% | 100% | 0.90582 | 100% |
| Qronos INT3 | 3.66 MiB | **9.5×** | 100% | 100% | 0.89970 | 99.33% |
| Qronos INT2 | 2.56 MiB | **13.6×** | 99.04% | 97.40% | 0.85218 | 94.08% |
| GeoD 三值 | 2.09 MiB | **16.7×** | 99.34% | 98.83% | 0.83427 | 92.10% |

压缩倍数用 FP32 教师文件的实际字节数除以[打包后的 Actor 文件字节数](benchmarks/models.json)，包含尺度、偏置、归一化参数和浮点输出层。作为参照，同样数量的权重从 FP32 改用 INT8，单看权重编码可压缩 4×。这里没有实测 INT8 基线。当前加载器会将权重解包为浮点张量，表中倍数只衡量文件大小。

结果来自 Isaac Lab / MuJoCo-Warp。30 秒测试覆盖 10,240 个起点，60 秒覆盖 5,120 个。所有版本都未根据物理评测的失败案例做针对性恢复。详见[评测说明与原生 MuJoCo 复核](docs/evaluation.md)。

## 普通 Qronos 对照

| 方法 G64 | 30 秒成功率 | 60 秒成功率 | 60 秒回报 |
|---|---:|---:|---:|
| 普通 INT3 → 完整 INT3 | 99.98 → 100% | 99.94 → 100% | 0.89561 → 0.89970 |
| 普通 INT2 → 完整 INT2 | 93.67 → 99.04% | 88.07 → 97.40% | 0.79212 → 0.85218 |
| 普通三值 → 完整 Qronos 三值 | 0 → 94.80% | 0 → 88.89% | 0.03033 → 0.74686 |
| 完整 Qronos 三值 → 完整 GeoD | 94.80 → 99.34% | 88.89 → 98.83% | 0.74686 → 0.83427 |

普通组在物理仿真中用浮点教师采集固定轨迹，前九层做一次带偏置校正的 Qronos，直接使用教师输出头。两组主干均拟合 49,152 个状态。完整组额外做初版拟合与输出头回采，总计算量不同。40 个文件中包含 24 个校准文件，教师训练已接触这批动作。30 秒学生跑两遍取均值，教师和 60 秒测试跑一遍。详见[各次通过数](results.csv)。普通三值的失败只描述这里的具体设置。

## 工作流

**量化策略走到哪里，就请浮点教师在那里示范。** 量化会改变关节动作，机器人随后到达的姿态也会改变。因此，先用教师示范生成初版，再让初版自己控制 G1，采集真正需要校准的状态。

![三轮校准。第一轮用教师各层输出拟合初版，第二轮在初版到达的状态上重新拟合前九层，第三轮用量化主干的隐藏特征和教师动作拟合浮点输出层。](docs/workflow.svg)

三轮都使用同一个冻结的世界模型。每一步，当前策略选择动作，世界模型根据动作和当前状态预测下一帧。浮点教师始终冻结。后两轮由学生控制机器人，教师只提供监督。

1. **教师示范。** 浮点教师跟踪 24 个校准文件中的参考动作。用教师各层的输出作为目标，通过 Qronos 逐层拟合初版的全部 10 层。GeoD 的初版也用 Qronos，码本设为三值。
2. **校准前九层。** 初版接管控制。把它看到的观测历史和参考动作同时交给教师。拟合每一层时，输入来自学生已经量化的前几层，目标来自教师的对应层。INT3、INT2 使用 Qronos，三值可选 Qronos 或 GeoD。**GeoD 是我们研究的一个三值优化器。**
3. **校准输出层。** 将更新后的前九层接上教师原有的浮点输出层，再跑一轮。每一步都将学生实际产生的 256 维隐藏特征与教师在相同状态下给出的 29 维动作配对。用岭回归闭式求解最后一层的权重和偏置。

**部署时只需要 Actor。** 策略读取 10 帧观测历史和 10 帧未来参考，输出 29 个关节的目标偏移量。教师和世界模型都留在离线校准阶段。

### 文件里存了什么

三种方案都压缩前九层的 9,101,312 个矩阵权重，占全部线性层矩阵权重的 **99.92%**。G64 表示沿每个输出通道的输入方向，每 64 个权重共享一个 FP16 尺度，最后一组可以不足 64 个。

- INT3 和 INT2 分别使用 8 级和 4 级整数码，另存每组的零点。
- 三值使用负、零、正三个码，每 5 个码打包到 1 个字节。
- 所有偏置、归一化参数和最后一层的 29 × 256 权重都保留浮点。

## 从教师生成三种 Actor

**本仓库不分发任何模型权重。** 请自行准备有权使用的教师与世界模型联合检查点，以及对应的动作和机器人数据。

需要带 BF16 支持的 NVIDIA GPU、对应 CUDA 版 PyTorch 和 MuJoCo。GeoD 还需要可用的 `nvcc`。已在 Linux、RTX 4090 上运行。只使用 INT2 或 INT3 时无需编译 CUDA 算子。

准备方法见[输入和复现](docs/inputs.md)。**当前上游 main 随附的 93 维示例与这里的 99 维模型不兼容。**

```bash
python -m pip install -e '.[sim]'
export CKPT=/path/to/compatible_checkpoint.pt
export DATA=/path/to/data
python -m g1quant check --checkpoint "$CKPT"
bash quantize.sh --checkpoint "$CKPT" --data "$DATA" --method all --out artifacts
```

也可以把 `all` 换成 `int3`、`int2` 或 `geod`。输出为同名的 `.npz` 和 `.json`。JSON 记录校准耗时、分组数、编码统计和 SHA-256。重跑时请指定新目录以保留原结果。

`--method qtri` 单独运行完整 Qronos 三值。普通组可用如下命令复核。默认用原生 MuJoCo 在 CPU 上采集教师数据，再在 GPU 上拟合。若已有对应的物理教师记录，传入 `--tape path.pt`，要求含 `f, clip, length` 三个长度为 4,096 的向量和 `obs[128,4096,99]`，起点种子 710。原始 GPU 物理轨迹未附带。

```bash
python plain.py --checkpoint "$CKPT" --data "$DATA" --out runs/plain
```

## 直接使用现有 Actor

已有兼容的压缩文件时，在本目录安装基础依赖即可推理。以下以本地生成的 INT3 文件为例。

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

零输入只检查接口。实际策略需要按原顺序拼接的 10 帧观测和 10 帧未来目标。输出为关节目标的缩放偏移量，不能直接作为电机指令。项目仅在仿真中验证。

## 原生 MuJoCo 复核

```bash
python -m g1quant evaluate --actor artifacts/geod.npz --data "$DATA" \
    --seconds 60 --starts 8 --out runs/geod-60.csv
```

使用 `--actor "$CKPT"` 可对照浮点教师。设置 `--starts 1` 可先做每个动作文件一个起点的快速检查。详见[评测说明](docs/evaluation.md)。

## 测试

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

CPU 测试覆盖位打包、三值编码、条件舍入、输出层求解和三种合成策略的完整读写，无需任何预训练模型。GPU 环境额外检查 GeoD CUDA 算子。

## 来源与许可

Qronos 的舍入规则参照 [Zhang 等，ICLR 2026](https://arxiv.org/abs/2505.11695)。动作跟踪任务源于 [SuperMimic](https://github.com/HybridRobotics/supermimic)。本项目适配 [Chong Zhang 的独立复现](https://github.com/zita-ch/supermimic_vibed/tree/a1508d42c9d1699a52e8233ab16d08c488441ab9)。

本项目新增源码采用 [MIT](LICENSE)。保留的复现代码及其改动见[第三方说明](THIRD_PARTY_NOTICES.md)。数据、模型和机器人资产须另行取得，项目许可不替代它们各自的许可。
