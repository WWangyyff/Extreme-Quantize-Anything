# Control · check the teacher, the deployment boundary and the metric

Use `supermimic/vibed/results.csv` and `supermimic/transformer/results.csv`
with their adjacent READMEs for published rows. All results here are simulated.
Vibed uses fixed-duration starts. Transformer uses complete clips. Keep the
protocols separate.

## The teacher fails too

**Archive · transfer check.** The Joint Muon iteration-1600 EMA policy trained
on BONES-SEED was calibrated and evaluated on LAFAN1 G1. At 60 s the teacher
achieved 78.03%, INT3 G64 including attention 78.24%, and keeping attention
floating 77.85%. The teacher and full-coverage model both failed all 768
get-up starts. The two compressed files were 0.720 and 1.723 MiB respectively.

**Published · different protocol.** On BONES-SEED G1 the teacher failed 72
of 12,949 clips and the INT3 Actor failed 74. Mean normalized returns were
0.939025 and 0.936970. The fit used 8,025 unique IDs disjoint from evaluation.
Teacher exposure is possible. No direct Qronos row exists for this adapter.

**Conclusion.** High retention can coexist with zero success on an important
slice. Changing library, starting conditions and horizon together prevents
a causal claim about dataset size, attention or architecture utilization.

**Next test.** Check motion conversion, action units, normalization, reference
timing and reset rules. Run the same teacher across matched windows before
attributing a failure to compression. Restore attention for diagnosis only
if a matched comparison justifies the extra bytes.

## A successful recipe with a narrow deployment target

**Published · Vibed.** Only the Actor ships. Roll the teacher in a frozen
floating world model, fit a draft, then collect draft trajectories. Pair
student layer inputs with teacher outputs at those same states. Fit the body
once. Collect features again with the quantized body and a floating action
head. Fit the head by ridge regression against teacher actions. Evaluate the
reloaded Actor in physics without the world model. LoopQ inspired the use of
states visited by the draft. See `REFERENCES.md`.

| G64, 60 s | Direct Qronos | Full Qronos | Full GeoD |
|---|---:|---:|---:|
| INT3 | 99.94% | 100.00% | unmeasured |
| INT2 | 88.07% | 97.40% | unmeasured |
| Ternary | 0.00% | 88.89% | 98.83% |

GeoD is a ternary optimizer we developed. The ternary comparison has two
separate questions. Hold Qronos fixed to compare workflows. Hold the full
workflow fixed to compare solvers. The full solvers also differ in search
and scale updates. For the Transformer the two full ternary files both use
451,524 bytes and fail 140 (Qronos) and 119 (GeoD) clips.

**Boundary.** Vibed's 40 files include 24 used for calibration. Its 5,120
starts at 60 s can overlap. Never describe these as 5,120 unseen motions.
The original compressed rows exclude targeted repair.

## Almost all starts succeed, yet return lags

**Published.** Vibed G64 ternary reaches 5,060/5,120 completions and
0.83427 return. Teacher return is 0.90582. INT3 returns 0.89970.

**Archive · paired accounting.** Successful starts contributed 90.14% of
the total teacher-minus-student return gap. Even perfect scores on the 60
failed starts with all other scores fixed would bring the mean only to
about 0.84272. A separate CPU MuJoCo check passed 318/320 ternary starts
at 60 s in FP32. Its subset and arithmetic differ from the GPU benchmark.

**Next test.** For a return objective, separate tracking, smoothness and
limits on jointly successful starts. For a survival objective, inspect time
to failure and motion families. Avoid optimizing one metric by silently
substituting the other.

## Smaller groups and a more exact solve can both lose

**Archive · one fit per variant.** G128, G64 and G32 GeoD files took
1.948, 2.085 and 2.355 MiB. Success at 60 s was 97.89%, 98.83% and 97.58%.
G32 had the highest return, 0.83884 versus G64's 0.83427.
On identical draft weights and rollout inputs, replacing sequential G64
scale updates with a bounded joint solve took median 3.843 vs 4.427 seconds
from ready model through packing over three timings. Success fell to 96.88%
and return to 0.82360. Timings exclude physics.

**Hypothesis.** Optimizing the current local solve can change the following
discrete choices. **Next test.** Freeze codes and compare scales first, then
unlock code search. Report both reconstruction and closed-loop performance.

## From-scratch training has a different success criterion

**Archive.** A simplified ternary Actor trained from random initialization
using world-model rewards improved average short tracking in three seeds.
Each seed completed 0/40 motions from their first frames. The network,
inputs and capacity differed from the teacher. This experiment neither
tests full-size scratch training nor establishes a limit on ternary control.
Keep it separate from PTQ comparisons.
