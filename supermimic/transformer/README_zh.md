# SuperMimic Transformer · Joint Muon G1

[English](README.md) · **简体中文** · [结果 CSV](results.csv) · [上游与论文](../../REFERENCES.md) · [G1 · Arm CPU 加速与复测](../cpu/README_zh.md)

### INT3 G64

[**观看浮点教师与 INT3 并排仿真**](https://wwangyyff.github.io/Extreme-Quantize-Anything/?lang=zh#transformer) · [**下载 INT3 G64 权重**](https://wwangyyff.github.io/Extreme-Quantize-Anything/downloads/supermimic-g1-bones-int3-g64.zip) · [ZIP](../../docs/downloads/supermimic-g1-bones-int3-g64.zip)

在 BONES-SEED 的 12,949 段 G1 仿真动作上，Actor 从 **6.679 MB 压到 0.755 MB（8.84×）**，平均归一化回报从 0.939025 变为 0.936970，整段成功率从 99.444% 变为 **99.429%**。未做真机测试。

**平均归一化回报保留率 99.78%**，取 INT3 与教师的平均回报之比。每段等权，提前终止后的剩余步数计零。

从本目录执行下方「准备与运行」中的依赖安装和源码准备步骤，执行到 `python prepare_sources.py "$META" "$UNI"` 即可。只检查 Actor 时无需 GPU、教师权重或动作库，可在克隆前设置 `GIT_LFS_SKIP_SMUDGE=1` 跳过大文件。以下命令解压仓库中的下载包并验证 CPU 前向输出。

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

请将 `int3.npz`（755,442 字节）与 `int3.json` 放在一起。加载时展开为浮点。该 Actor 由 MetaCircle AI Joint Muon 的策略经量化、回采和动作头重拟合得到，随包提供 Apache-2.0 的 LICENSE 和上游 NOTICE。训练数据包含 [Bones Studio](https://bones.studio/) 的动作数据。请遵循 [BONES 许可](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md)，包括对高风险用途和竞争性数据集的限制。

### 评测结果

**M5 仿真输入回放，未在 G1 真机测试**。INT3 G64 单步中位数为 **209.33 → 86.08 μs**（连续调用，2.43×），每次先休眠 20 ms 时为 **2.284 → 0.737 ms**。仅计 Actor 前向，详见[原加载器和分组 SDOT 对照](../cpu/README_zh.md)。计时用 LAFAN1 校准版，下表是另一份 BONES-SEED 校准权重的任务结果。

采用 [MetaCircle AI 的 2026-11-26 Joint Muon 记录](https://github.com/MetaCircleAI/supermimic-speedrun/tree/d5a951904b001d3ab948fd5cb32b318dc69f6336/records/2026-11-26_joint_muon)，读取第 1,600 轮联合检查点中的 `pi`，环境定义来自 [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic/tree/d78a5e2bc26ee26c3a94ae10418b7fb9018836ee)。这组结果没有单独跑静态 Qronos。所有低比特行都使用完整流程，没有针对性恢复。

| 方法 G64 | Actor 字节 | 压缩 | 失败 / 12,949 | 成功率 ↑ | 校准与打包 s |
|---|---:|---:|---:|---:|---:|
| FP32 | 6,678,564 | 1× | 72 | 99.444% | — |
| INT3 | 755,442 | 8.84× | 74 | 99.429% | 4.91 |
| INT2 | 545,298 | 12.25× | 91 | 99.297% | 4.87 |
| Qronos 三值 | 451,524 | 14.79× | 140 | 98.919% | 4.81 |
| GeoD 三值 | 451,524 | 14.79× | 119 | 99.081% | 6.77 |

相同大小下 GeoD 比完整 Qronos 三值少失败 21 次。GeoD 是我们研究的一个三值优化器。计时为 RTX 4090 上从教师回采到打包的实测值，初始化、首次 CUDA 编译和物理评测另列在 CSV 中。

### 校准与评测

1. 对公开清单中的 129,487 个动作 ID 排序，用 PCG64 种子 0 无放回抽出 12,949 个评测动作。只从剩余 116,538 个动作中取长度超过 138 帧的动作，按种子 0、710 各抽 4,096 个窗口，历史运行共覆盖 8,025 个不同 ID，与评测 ID 零重叠。教师可能见过评测动作，演员和动作家族也没有隔离。
2. 在冻结的世界模型里并行走 128 步。教师轨迹拟合 Qronos 初版。初版回采后，每层用学生输入对应同一状态下的教师层输出。两次拟合各取 49,152 个状态。最终 1,665,181 个参数中有 1,655,040 个权重按 G64 量化，涉及 17 个矩阵，包括 8 个无偏置注意力投影。
3. 用量化主干再采一次。将 192 维学生隐藏特征和教师的 29 维动作配对，岭回归闭式拟合浮点动作头。部署端只加载 Actor。
4. 历史 GPU 仿真采用 Vibed 的 Isaac Lab / Newton / MuJoCo-Warp 与 Uni-SuperMimic 的运动学和奖励定义。每段从首帧开始，跟踪至末帧或失败。使用本地重建的 G1 数据库。这是子集评测，不是官方全库榜单。

### 准备与运行

从本目录执行。使用独立 Python 3.12 环境，CUDA PyTorch、支持 BF16 的显卡，GeoD 另需 nvcc。`requirements.txt` 会以可编辑方式安装同仓库的共享工具，无需 Vibed 的权重或动作。将下列两个外部仓库放在本项目之外，固定版本后由脚本校验 9 个源文件的 SHA-256。请从对应仓库取得完整检查点，注意 Git LFS 指针。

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

将匹配的 G1 MJCF 与网格放在 `data/g1_description/g1_29dof.xml` 和 `data/g1_description/meshes/`。从 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 取得许可后，仅需 G1 包。转换器使用上游 120→50 Hz 转换，保留清单中的动作，缓存分段文件到 `clips/`。已有匹配的完整库时可直接运行第二条命令，二选一。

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

其他选项为 `int2`、`qtri`、`geod`，输出为 `runs/<method>.npz`。同名 JSON 保存网络结构与校准记录。压缩版用 `jbase.load_actor` 同时读取 NPZ 和 JSON，无需再加载教师。表格仅统计参数归档的大小。`cpu-check fp` 可复核教师。CPU 使用原生 MuJoCo 做小规模检查，结果不能直接与表格逐位比较。[GPU 评测循环](evaluate_warp.py) 需要上游仿真器提供初始化好的 4,096 环境 TrackingSim、Warp 和历史运行时，本包没有包含该环境启动器。
