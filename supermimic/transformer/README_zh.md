# SuperMimic Transformer · Joint Muon G1

[English](README.md) · **简体中文** · [结果 CSV](results.csv) · [上游与论文](../../REFERENCES.md)

采用 [MetaCircle AI 的 2026-11-26 Joint Muon 记录](https://github.com/MetaCircleAI/supermimic-speedrun/tree/d5a951904b001d3ab948fd5cb32b318dc69f6336/records/2026-11-26_joint_muon)，读取第 1,600 轮联合检查点中的 `pi`，环境定义来自 [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic/tree/d78a5e2bc26ee26c3a94ae10418b7fb9018836ee)。这组结果没有单独跑静态 Qronos。所有低比特行都使用完整流程，没有针对性恢复。

| 方法 G64 | Actor 字节 | 压缩 | 失败 / 12,949 | 成功率 ↑ | 平均归一化回报 ↑ | 校准与打包 s |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 6,678,564 | 1× | 72 | 99.444% | 0.939025 | — |
| INT3 | 755,442 | 8.84× | 74 | 99.429% | 0.936970 | 4.91 |
| INT2 | 545,298 | 12.25× | 91 | 99.297% | 0.925110 | 4.87 |
| Qronos 三值 | 451,524 | 14.79× | 140 | 98.919% | 0.882847 | 4.81 |
| GeoD 三值 | 451,524 | 14.79× | 119 | 99.081% | 0.918259 | 6.77 |

相同大小下 GeoD 比完整 Qronos 三值少失败 21 次。GeoD 是我们研究的一个三值优化器。计时为 RTX 4090 上从教师回采到打包的实测值，初始化、首次 CUDA 编译和物理评测另列在 CSV 中。

### 校准与评测

1. 对公开清单中的 129,487 个动作 ID 排序，用 PCG64 种子 0 无放回抽出 12,949 个评测动作。只从剩余 116,538 个动作中取长度超过 138 帧的动作，按种子 0、710 各抽 4,096 个窗口，历史运行共覆盖 8,025 个不同 ID，与评测 ID 零重叠。教师可能见过评测动作，演员和动作家族也没有隔离。
2. 在冻结的世界模型里并行走 128 步。教师轨迹拟合 Qronos 初版。初版回采后，每层用学生输入对应同一状态下的教师层输出。两次拟合各取 49,152 个状态。最终 1,665,181 个参数中有 1,655,040 个权重按 G64 量化，涉及 17 个矩阵，包括 8 个无偏置注意力投影。
3. 用量化主干再采一次。将 192 维学生隐藏特征和教师的 29 维动作配对，岭回归闭式拟合浮点动作头。部署端只加载 Actor。
4. 历史 GPU 仿真采用 Vibed 的 Isaac Lab / Newton / MuJoCo-Warp 与 Uni-SuperMimic 的运动学和奖励定义。每段从首帧开始，跟踪至末帧或失败。将累计奖励除以 0.1 × 计划步数，未走完的步数贡献零分，然后等权平均各段。使用本地重建的 G1 数据库。这是子集评测，不是官方全库榜单。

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
