# Third-party notices

## Included source

`g1quant/_vibed/` uses the independent [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed/tree/a1508d42c9d1699a52e8233ab16d08c488441ab9) implementation. Copyright (c) 2026 ETH Zurich, Chong Zhang. The [original MIT notice](g1quant/_vibed/LICENSE) travels with this directory, including in Python wheels.

- `motion.py`, `mdp.py` and `rotations.py` preserve the reference motion, state, reward and rotation definitions.
- `kinematics.py` accepts a user-supplied model path. `robot.py` keeps the motor constants and joint conventions without the simulator configuration. `networks.py` retains the frozen dynamics network without the training heads.
- The standalone policy and evaluation code use the same feature order and control conventions.

## Algorithm credits

- Shihao Zhang, Haoyu Zhang, Ian Colbert and Rayan Saab. [Qronos, ICLR 2026](https://arxiv.org/abs/2505.11695). The local implementation adapts Algorithm 1 to G64 grids, centered activations, bias correction and regularization toward the teacher. The reference [Brevitas file](https://github.com/i-colbert/brevitas/blob/fa88103f1f2b7d04aac3eedc66a274dcfda1c1fa/src/brevitas/graph/qronos.py) specifies BSD-3-Clause. Its [notices](licenses/Brevitas.txt) are supplied for reference. This package does not import or bundle Brevitas.
- [SuperMimic](https://github.com/HybridRobotics/supermimic), [paper](https://arxiv.org/abs/2610.28480). The original implementation is [Apache-2.0](https://github.com/HybridRobotics/supermimic/blob/d6544542d7fccca325658216f9fc786d1cb52931/LICENSE). The adapter in this package targets the independent implementation above. No official code or model is bundled.

## External inputs

- [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) motion capture data by Ubisoft La Forge is subject to [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The [retargeting dataset card](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) preserves this distinction. Motion files are not included.
- For G1 assets consult the [Unitree BSD-3-Clause notice](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/blob/main/LICENSE) and any file-specific notices. The robot description, meshes, converted assets and recordings are not included.
- Checkpoints and compressed policy files are not licensed by this source tree. Obtain appropriate permissions for any models, data and assets you use or redistribute. Repository metadata and benchmark hashes do not confer permission to distribute any external artifact.

No affiliation with or endorsement by the upstream authors or organizations is implied.
