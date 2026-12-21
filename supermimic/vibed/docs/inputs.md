# 兼容输入

## 联合检查点

需要可通过 PyTorch 的 `weights_only=True` 加载的字典。`pi` 为教师 Actor 状态字典，`wm` 为与该教师及状态定义匹配的世界模型状态字典。请只使用有权访问且可信的输入。

| 输入项 | 约定 |
|---|---|
| 教师观测 | 每帧 99 维，10 帧历史，最早帧在前 |
| 运动目标 | 连续 10 帧未来参考，每帧 73 维，共 730 维 |
| 隐变量 | 32 维，解码器首层输入为 1,022 维 |
| 动作 | Unitree G1 SDK 顺序，29 个关节 |
| 世界模型 | 旧版状态增量预测器，冻结使用 |

`python -m g1quant check --checkpoint "$CKPT"` 在 CPU 上检查关键维度和世界模型状态字典。维度相同仍需核对归一化、关节顺序和坐标约定。仅有教师的推理权重不足以运行回采。

## 没有检查点时

可从 [supermimic_vibed 的兼容版本](https://github.com/zita-ch/supermimic_vibed/tree/a1508d42c9d1699a52e8233ab16d08c488441ab9) 开始，按其说明准备仿真环境、获取数据并训练自己的联合模型。

```bash
git clone https://github.com/zita-ch/supermimic_vibed.git
cd supermimic_vibed
git checkout a1508d42c9d1699a52e8233ab16d08c488441ab9
```

参考该提交的 README 完成容器设置后，使用其 `tools/download_data.sh`、`run_train.sh`。训练输出在 `logs/<run>/ckpt_*.pt`。回到本项目，用 `check` 检查自己的模型。训练所得的新策略不保证复现表中成绩。

上游后续修改了观测、目标采样和世界模型。已检查 [新版示例](https://github.com/zita-ch/supermimic_vibed/tree/2a26b2f8c4d616e16361a616fe659c7d4acdf317/checkpoints) 的观测为 93 维，不能靠补零替换。本文评测用的联合模型来自已有训练环境，未附在仓库中。

## 数据根目录

```text
data/
├── lafan1_g1/                   40 个重定向 CSV
└── g1_description/
    ├── g1_29dof.xml             从匹配的 URDF 转换生成
    └── meshes/                  MJCF 引用的网格
```

本项目直接读取 CSV 和 MJCF。量化与原生评测都不依赖 Isaac Lab 的 USD 资产。请不要用其他 G1 变体替换模型。40 个文件按文件名排序，与 `g1quant/motions.json` 一一对应。文件序号从零开始，除以 5 余数为 0、1、2 的 24 个文件参与校准。

## 环境

量化验证用 PyTorch 2.11.0+cu130、MuJoCo 3.12.0、RTX 4090。每轮 4,096 条轨迹，每条至多 128 个控制步。主干拟合抽取 24,576 对时刻，合计 49,152 条输入。浮点头使用末轮有效状态。GPU 上应先安装与驱动匹配的 CUDA PyTorch。GeoD 使用当前 GPU 的计算能力编译 `pairs.cu`，临时库仅用于离线拟合。

若镜像中出现 `libtorch_cuda_linalg.so` 加载错误，优先用根目录的 `quantize.sh`。脚本从当前 PyTorch 环境定位共享库，仅在当前进程中设置查找路径。可设置 `PYTHON` 选择解释器。
