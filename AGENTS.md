# Extreme Quantize Anything

For PTQ planning, new model ports, inference acceleration or failure diagnosis, start with the
[quantization skill](agent/extreme-quantize-anything/SKILL.md). Read the relevant
model README for its CLI, data splits and licensing. Other repository work can
skip the skill.

Keep model environments separate. Keep local checkpoints, raw examples and
credentials out of contributions. When changing public results, update both
root READMEs from the same evidence. Run `python -m unittest discover -s tests`
at the repository root to check the published aggregates without a GPU.
