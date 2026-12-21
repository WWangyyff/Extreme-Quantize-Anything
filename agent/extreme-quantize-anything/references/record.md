# A run record for a decision

Copy the relevant fields into the experiment directory or the response.
Leave unmeasured values unknown. Keep failed, stopped and invalid runs distinct.

```markdown
## Question
- Target component and checkpoint revision
- Device, time or memory limit, metric direction, quality and size thresholds
- Calibration, selection and final split IDs or hashes, overlap and known exposure
- Hypothesis and the observation that would argue against it

## Comparison
- Reproduction command, code revision, seeds, preprocessing and evaluator
- Quantized tensors, exemptions, grouping axis, scales, zero points, packing
- Data source, number of examples, sampling unit, supervision and regularization
- Intended change and other differences between rows

| Run | Status | Metric and denominator | Packed bytes | Fit / eval time | Peak memory |
|---|---|---|---|---|---|
| Teacher | | | | | |
| Direct | | | | | |
| Candidate | | | | | |

## Runtime comparison when applicable
- CPU model, OS, ISA gate, compiler flags, threads, batch and input lengths
- File codebook, working layout, activation dtype, accumulator and float exceptions
- Setup time, warmup, repetitions, timed boundary, median and tail latency
- Resident arrays, scratch and measured peak, each with units
- Matched layer error, task drift, changed outcomes and hardware still untested

## Decision
- Evidence path and reload check
- Observations, including regressions and uncertainty
- Supported conclusion within this setup
- Possible explanation and competing explanation
- Keep or reject, next discriminating test and stopping rule
```

For binary outcomes on the same starts, report wins and losses separately.
For example, 54 wins and 46 losses among 5,120 starts mean **8 net wins**
and **100 changed outcomes**. The change is +0.15625 percentage points.
Those starts can share motion files. A claim about new motions needs evidence
across motions. For WER pool error counts and reference words before dividing.
For several valid candidates, discard those that exceed hard limits, then
rank on the stated objective using development results.
