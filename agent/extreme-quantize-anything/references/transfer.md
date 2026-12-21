# Transfer questions · what is known and what remains a proposal?

Use the closest precedent for the failure mechanism. Treat a new domain
as a new experiment even if it also uses Transformer blocks.

## Predictive world models

**Archive · invalid run.** In an early LeWM PushT planning check, setting
poses without updating the rendering space made the current and goal images
identical. The first planning run was discarded. This says nothing about
the quality of the quantizer.

**Next test.** Render a known moving sequence. Verify object positions,
goal offset and relative vs absolute action units against recorded states.
Check the reference predictor before comparing latent errors. Then compare
ranking of the same candidate action sequences and actual planning success
with matched seeds. In this task the predictor itself is a compression
target. In SuperMimic it is a frozen calibration tool outside the Actor.

## Diffusion · untested proposal

**Hypothesis.** A state that benefits from one floating denoising step might
be valuable for calibrating the shared low-bit denoiser. The control
experiments in [rollouts](rollouts.md) give a reason to test the second
claim separately.

1. Freeze a small-step sampler, prompts, initial noise, scheduler state,
   per-step random increments, guidance and scoring rule. Reproduce an
   all-float and an all-quantized rollout before branching.
2. On the same student state, substitute one teacher step. Continue each
   branch with the student on its own new state and matched random draws.
   Measure terminal quality difference. A teacher-distance score measures
   agreement only. State the actual quality criterion.
3. For four steps, all 16 float/student paths are feasible for a small
   diagnostic. Test interactions and shuffled rankings. Do expensive
   branching only within the budget.
4. Separately compare uniform timestep calibration against prioritized
   calibration with identical sample and fit budgets. Track extra scoring
   compute. Evaluate on new prompts and seeds. Reject the prioritization if
   rollout gains fail to translate into better fitted models.

No completed diffusion benchmark or release is claimed here.

## Language models · untested proposal

**Hypothesis.** Candidate score differences from Whisper may help preserve
token choices. For sequence preferences, measure whether the compressed
model preserves a preferred/rejected response margin conditional on the
same prompt. Predefine length handling and use held-out prompt families.
Teacher agreement and human preferences answer different questions.
A closed-form approximation to a logit margin does not implement DPO.
Test actual free generation, repetition and task quality alongside margins.
