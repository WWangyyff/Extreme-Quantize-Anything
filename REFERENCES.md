# 来源、论文与许可 / Sources, papers and licenses

感谢以下工作。本项目提供独立的低比特适配与实验结果。第三方代码、模型和数据各自受原条款约束。引用论文不代表作者对本项目的认可。

These adapters and measurements build on the following projects. Their original terms apply separately to source, checkpoints and datasets. No upstream endorsement is implied.

## Qronos

- Zhang et al. [Qronos: Correcting the Past by Shaping the Future... in Post-Training Quantization](https://arxiv.org/abs/2505.11695). [Reference implementation in Brevitas](https://github.com/i-colbert/brevitas/blob/fa88103f1f2b7d04aac3eedc66a274dcfda1c1fa/src/brevitas/graph/qronos.py). Local group, damping and bias settings are described with each adapter. See [notices](supermimic/vibed/THIRD_PARTY_NOTICES.md) and [Brevitas license](supermimic/vibed/licenses/Brevitas.txt).

## LoopQ · VLA 闭环校准 / On-policy calibration for VLAs

- Yanlong Chen et al. [Quantizing in the Loop: Drift-Aware Ultra-Low-Bit Vision-Language-Action Models](https://arxiv.org/abs/2611.30178) (2026) · [LoopQ code](https://github.com/ForeverBlue816/LoopQ).

LoopQ 是我们设计 SuperMimic 校准流程的灵感来源之一。它让量化策略自己执行任务，再用实际访问的状态做校准。我们把这一思路用在冻结的世界模型中，让初版量化 Actor 控制机器人，再请浮点教师在这些状态上提供逐层拟合目标。

LoopQ inspired the rollout stage of our SuperMimic calibration workflow. It calibrates a quantized policy on states the policy visits during its own rollouts. We adapt this idea by letting a draft quantized Actor control the robot in a frozen world model and asking the floating-point teacher for layer targets at those same states.

## SuperMimic

- [SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model](https://arxiv.org/abs/2610.28480) · [HybridRobotics](https://github.com/HybridRobotics/supermimic).
- Chong Zhang, ETH Zurich. [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed/tree/a1508d42c9d1699a52e8233ab16d08c488441ab9). The included subset and edits are listed in [third-party notices](supermimic/vibed/THIRD_PARTY_NOTICES.md). [Original MIT license](supermimic/vibed/g1quant/_vibed/LICENSE).
- [MetaCircle AI speedrun, Joint Muon record](https://github.com/MetaCircleAI/supermimic-speedrun/tree/d5a951904b001d3ab948fd5cb32b318dc69f6336/records/2026-11-26_joint_muon) · [Motphys Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic/tree/d78a5e2bc26ee26c3a94ae10418b7fb9018836ee). Transformer runtime sources and joint checkpoint are obtained separately.
- [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) · [dataset terms](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md). Training data includes Motion Data by [Bones Studio](https://bones.studio/). No motion samples are included.
- [Ubisoft La Forge LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) · [Robust Motion In-betweening](https://arxiv.org/abs/2102.04942) · [G1 retargeting and robot assets](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) · [Unitree Robotics](https://github.com/unitreerobotics/unitree_ros).
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) · [MuJoCo](https://github.com/google-deepmind/mujoco) · [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) · [Newton](https://github.com/newton-physics/newton).

## Depth Anything V2

- Yang et al. [Depth Anything V2](https://arxiv.org/abs/2406.09414) · [official source](https://github.com/DepthAnything/Depth-Anything-V2) · [Small weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) · [DA-2K evaluation](https://huggingface.co/datasets/depth-anything/DA-2K).
- [DINOv2](https://arxiv.org/abs/2304.07193) · [DINOv2 code](https://github.com/facebookresearch/dinov2) · [Vision Transformers for Dense Prediction](https://arxiv.org/abs/2103.13413) · [DPT code](https://github.com/isl-org/DPT).
- Lin et al. [Microsoft COCO](https://arxiv.org/abs/1405.0312) · [COCO downloads](https://cocodataset.org/#download). Only calibration filenames are listed.

## Whisper

- Radford et al. [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) · [OpenAI Whisper](https://github.com/openai/whisper) · [MIT license](https://github.com/openai/whisper/blob/main/LICENSE).
- Panayotov et al. [LibriSpeech](https://doi.org/10.1109/ICASSP.2015.7178964) · [OpenSLR 12](https://www.openslr.org/12/) · [JiWER scoring](https://github.com/jitsi/jiwer).
