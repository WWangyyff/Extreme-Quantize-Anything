---
name: extreme-quantize-anything
description: Plan or run INT3, INT2 and ternary post-training quantization, compare a direct Qronos baseline with task-aware calibration, optimize low-bit CPU inference, and diagnose regressions in control, vision or autoregressive models. Use for runtime profiling, Arm kernels, new model ports, failed PTQ runs and reviews of quantization evidence.
---

# Extreme Quantize Anything

Match the requested scope. For a plan or diagnosis, use existing evidence and
stop before running experiments. For an authorized run, work within the stated
hardware, time, data and deployment constraints. Report in the user's language.

## Choose a precedent by symptom

Read just the relevant reference. **Published** identifies repository results.
**Archive** identifies earlier exploratory measurements summarized here. Their
raw runs are outside this release. **Hypothesis** and **Next test** require new
evidence. A missing or interrupted measurement stays unknown.

| Problem | Read |
|---|---|
| CPU inference, compressed weights that run slowly, or a new deployment device | [Acceleration workflow](references/acceleration.md) |
| A weak teacher, improving survival but poor tracking, or expensive attention | [Control and evaluation](references/control.md) |
| More calibration rounds hurt, sensitive examples backfire, a simulator proxy improves, or a local repair breaks other behavior | [Closed-loop failures](references/rollouts.md) |
| A residual network drifts, a head refit stalls, or fewer bits make a larger file | [Vision and storage](references/vision.md) |
| Repetition, a shared embedding, or teacher-forced scores disagree with decoding | [Speech and generation](references/speech.md) |
| A new domain, world-model planning, diffusion or preference supervision | [Transfer questions](references/transfer.md) |

In a checkout, read the chosen adapter's README and inspect its actual CLI.
Repository paths below are relative to the checkout root. If only this skill
is installed, use the supplied project or the [source repository](https://github.com/WWangyyff/Extreme-Quantize-Anything)
for code and results. The skill contains guidance, not model weights.

For a new port, trace one real example from preprocessing to the final
decision. List each candidate matrix once, including its aliases, input
axis, output consumer and residual path. Check attention projections that
use fused weights or functional calls, which a linear-module hook can miss.
Pick an adapter by the kind of feedback it must preserve. Reuse its packing
and fitting conventions only after checking shapes, group tails and bias
handling. First compare an unmodified forward pass with a captured and
replayed block. Then round-trip a quantized block before scaling to the
whole model. The repository uses weight-only PTQ with floating biases.
Keep ternary codes distinct from four-level INT2.

## Accelerate inference

For runtime work follow [the acceleration workflow](references/acceleration.md).
Start with the deployed artifact. Distinguish storage, working weights and
arithmetic. Check the target ISA and validate the complete task after timing.
Whisper Tiny and the two G1 actors illustrate different kernel choices.
Skip recalibration unless the requested change needs it.

## Make one decision at a time

1. **Define success.** Identify the deployable component, byte cap, quality
   metric and direction, failure limits and compute budget. Define acceptable
   degradation in task units. For WER use an absolute increase or an explicit
   error ratio. A higher-is-better retention rule reverses the decision for WER.
   Estimate packed codes, incomplete groups, scales, zero points, bias and
   exempt tensors. Count tied storage once if the loader preserves sharing.
2. **Verify the teacher.** Reproduce preprocessing, input units, stopping
   rules and a few reference outputs. Score the float model on the target
   distribution. If it fails there, report the absolute failure alongside any
   retention ratio. Check the pipeline before spending budget on a repair.
3. **Separate data roles.** Log calibration, development and final IDs by
   clip, image, speaker or prompt family where possible. Use development data
   to choose recipes. If tuning uses known failures, label the result as
   targeted recovery and reserve fresh examples for transfer claims.
4. **Establish a useful comparison.** Start with a direct grouped Qronos
   run where supported. Match coverage, codebook, group size, damping,
   sample budget, packing and evaluator. Record all differences. Compare
   bundles as bundles. If the baseline meets the target, keep it unless
   the user also requested an ablation or a tighter target.
5. **Trace a failing example.** Compare teacher and student on the same
   external input. Follow the student's actual activations through the packed
   prefix. Locate the first consequential disagreement at a residual sum,
   task interface or decision. For feedback systems also run each policy
   with its own subsequent observations. A fixed prefix answers a different
   question from free execution.
6. **Try the smallest discriminating change.** Choose a single intervention
   from the case notes. State what would disprove the proposed explanation.
   Keep the prior best artifact. If a cheap proxy improves while the target
   regresses, reject the change for that target. Recheck small gains against
   run variation and cases that flipped in both directions.
7. **Stop and report.** Reserve time for packing, fresh reload and task
   evaluation. Stop at the requested goal, budget or when no affordable test
   can resolve the uncertainty. Return the best feasible artifact or explain
   the unmet constraint. Include the teacher, direct baseline if measured,
   candidate, real bytes, metric denominators, fit and evaluation costs, peak
   memory scope and unresolved failures. Claim speedups only from runtime
   measurements on the deployment path.

## Preserve useful failures

Use [the run record](references/record.md) for a new comparison or a handoff.
Keep draft findings with the run. When asked to contribute a case, include
the comparison, evidence location, scope, confounders and next falsifying test.
Do not promote a single result to a universal rule.

For the original Qronos and LoopQ sources and adapter licenses, see
`REFERENCES.md` at the repository root.
