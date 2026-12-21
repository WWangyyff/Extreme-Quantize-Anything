# Closed-loop failures · what changed between two evaluations?

These are **archive** studies of SuperMimic G1. Only the original G64 anchor
is also in `supermimic/vibed/results.csv`. Earlier per-channel experiments
used different versions and subsets. Compare numbers within each experiment.
No model here was tested on a physical robot.

## More data, another pass or a different starting point?

**Observed · G64.** Fitting used 24,576 pairs per pass and a separate floating
head fit. Each 60 s evaluation covered 5,120 starts.

| Change | Success | Return |
|---|---:|---:|
| Original single body fit on draft data | 98.83% | 0.83427 |
| Refit using finished policy data | 95.78% | 0.82248 |
| Refit using half draft and half finished policy data | 97.54% | 0.83319 |
| Fresh fit on draft batch A | 96.52% | 0.82636 |
| Independent fresh fit on draft batch B | 97.75% | 0.83328 |
| Inherit original codes and fit on A | 98.98% | 0.83446 |
| Inherit again, new draft batch | 98.59% | 0.83392 |
| Inherit a third time, new draft batch | 97.03% | 0.82850 |

- Mixing recovered 90 net completions over finished-policy data alone.
  One file accounted for +96 and the other 39 together for −6.
- A and B split 8,192 trajectories by whole trajectory. Both restarted
  from the teacher. B never consumed A's output. Their difference measures
  sampling variation in this split.
- The two A fits used identical paired inputs. Inheriting helped relative
  to restarting on A. Against the original, 54 starts improved and 46
  regressed. Return on shared successes fell by 0.00150.
- Codes changed by 0.815%, 0.552% and 0.454% relative to the preceding
  version. Shrinking edits did not guarantee better survival.

**Conclusion.** Keep an earlier checkpoint. These runs varied data across
passes, so they cannot identify iteration count alone as the cause.
**Hypotheses.** Distribution coverage and initialization may both matter.
**Next test.** Cross restart vs inheritance with a frozen vs fresh batch
from the same sampler. Freeze head-fit policy and evaluation starts.

## A good intervention score can select poor fitting data

**Observed · diagnostic.** Rank draft states by random selection, action
disagreement, eight-step world-model return sensitivity to the initial action,
or gain from replacing the first action with the teacher. For sensitivity,
detach the policy and fix later actions. For the replacement, each branch
continues on its own observations. On the top tenth of the world-model pool,
one teacher step in physics changed 128-step normalized return by +0.85,
−2.07, +3.72 and +2.97 percentage points respectively. This measures a
temporary intervention with unchanged weights.

**Observed · separate refit.** Keep 12,288 uniform pairs and take the most
sensitive 12,288 of 122,880 candidates. The full-library 30 s rate over
10,240 starts, two repeats, fell from 99.34% to 96.74%. The eight-file
quantization holdout moved from 98.71% to 99.19%. The 60 s evaluation was
interrupted. No complete score is available. The counterfactual ranking was
diagnosed separately and was not the sampler in this refit.

**Hypothesis.** A teacher may rescue a state even when fitting it displaces
useful behavior elsewhere. Concentration on one motion is another possibility.
**Next test.** Compare per-file coverage and duplicate counts. Match coverage
and total pairs to uniform sampling, then check gains and regressions after
fitting shared weights. Do not count intervention successes as PTQ gains.

## Local dynamics and long-horizon acceptance

**Observed · earlier 1,024-start study.** Changing from GeoD to two-step
closed-loop candidate scoring reduced development body error from 0.66332
to 0.63390. Physical 60 s BF16 completions fell from 901 to 858. A separate
128-step search with 32-step derivative segments moved the output layer
from first in 47 of the final 48 raw rankings to first in 2 of the adjusted
rankings. This verified the ranking change. It lacked a matched control
for a survival improvement. The derivatives stopped at the actions.
Separate 32-step and segmented 128-step searches passed 902 and 899 of
1,024 physical starts at 60 s in BF16. Proposal and acceptance rules also
changed. These runs cannot isolate the effect of horizon length.

**Observed · combining simulators.** A separate trial used world-model
action derivatives to select trajectories, then paired physical and learned
rollouts for a decoder refit. Direct ternary inference passed 905/1,024
starts at 30 s. A previous GeoD run had passed 942/1,024. This historical
comparison justified keeping the prior artifact. It cannot isolate the
contribution of trajectory selection or pairing. A matched test would use
the same physical sample budget and compare random versus ranked starts
before changing how features are paired.

**Observed · interaction test.** Sum the measured 32-step behavior changes
of disjoint eight-row edits and compare with executing the combined edits in
the world model. Median relative errors for 2, 4, 8 and 16 edits were 52.8%,
65.6%, 79.8% and 102.4%. For pairs the median cosine was still 0.891.
High directional agreement left large magnitude errors.

**Next test.** Compare rankings against equal-budget random proposals within
each layer. Replay shortlisted combinations jointly. Record rank agreement,
actual task improvements and a no-change replay to measure simulation noise.
Treat a proxy as a screening tool until it predicts the deployment metric.

## An improved head can leave a hard motion broken

**Observed · older per-channel Actor.** On the same 1,024 starts at 60 s,
a copied teacher head passed 946, OLS on student features passed 998 and
ridge passed 1,005. On 58 selected get-up starts the teacher reached 18 s
on all 58. The copied head reached it on 8 and ridge on 5. That diagnostic
subset was selected for difficulty. In a separate 30 s repair test a shared
closed-form edit rescued two starts and lost three among 1,024.

**Observed · timing control.** On 273 failed get-up windows, select one
of four lead times for a five-step teacher takeover. Completion was 21.2%
by weighted sensitivity, 20.6% by shuffled sensitivity and 18.6% at random.
Among 900 restart snapshots where five teacher steps failed, a forward
first-order intervention succeeded 52 times and the reverse 57 times.
Snapshots can share a trajectory. These results give weak support for a
reliable direction of repair.

**Observed · targeted recovery.** A separate frozen per-channel policy
with 31 hidden-feature-triggered corrections used world-model proposals
and physics acceptance. A known get-up region improved from 0/128 to
128/128. The full library improved from 92.54% to 97.46% at 60 s. The
eight files held out from recovery moved from 88.96% to 88.77%. The local
windows overlap and their source file participated in fitting.

**Conclusion.** Offer known-library repair when explicitly in scope. Keep the
unmodified policy, record the exposure and test untouched families separately.
The published G64 recipe has no such patches. These failures do not establish
that contact-rich motions are impossible with ternary weights.
