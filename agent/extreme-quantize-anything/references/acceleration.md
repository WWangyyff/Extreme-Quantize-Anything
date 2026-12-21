# Accelerate a deployed model

Use this branch when a user asks for CPU latency, throughput, memory or
low-bit kernels. Preserve the original PTQ artifact and start from its
reloaded outputs. Run only the experiments the user has authorized.

## What to do first

1. Identify the actual target board, OS, compiler, available ISA and batch.
   For small controllers or on-device speech, start with batch-one CPU if
   that is the user's deployment target. Model size alone cannot predict
   a GPU crossover. For larger models, include transfer, launch and
   synchronization in any accelerator comparison. Honor CPU-only requests.
2. Freeze the inputs, task metrics and timing boundaries. Collect both
   common and difficult cases. Record model hash, device, thread budget,
   warmup, trials, load cost and steady-state latency. Count bytes for the
   file, runtime arrays, scratch and peak memory separately. Mark missing
   numbers unknown. Match decode rules, sequence lengths and retry behavior.
3. Benchmark the original float model if available, the existing unpacked
   low-bit loader, then an optimized float implementation of the same
   reloaded weights. Compare integer kernels against both paths on the
   same device. Time a single request and report tails for control.
4. Calculate the shape of each operation. For one vector, group outputs
   together, stream weights once and reuse activation quantization.
   For small token blocks, reuse weight tiles over a few tokens. For large
   matrix products, amortize conversion over rows and tile the attention.
   Separate preprocessing, attention, linear maps, readout and decoding.
5. Try the smallest useful change. Compare on-the-fly unpacking with
   pre-expansion of centered codes. Keep original group scales first.
   If conversion dominates, test per-channel INT8 derived from the same
   file and label the new rounding. If actions drift, retain a low-order
   activation residual and combine two integer dots. Name the operand
   being split. Check dot-product ranges before choosing accumulator types.
6. Test zero inputs, partial groups and non-contiguous tensors. Compare
   integer sums and rescaled layer outputs to a separate implementation
   using identical inputs. Follow this with action error and independent
   closed-loop rollouts, or free greedy transcripts including fallback.
   Report regressions, wins and losses on paired starts. Keep the old
   path if the target lacks the ISA or task behavior regresses.
7. Hand off a reproduction command, raw counts and a clear recommendation
   for the tested platform. A new platform needs a new measurement.
   For robots, benchmark offline and in simulation before considering any
   hardware deployment. This repository sends no motor commands.

## Whisper Tiny · published CPU case

Evidence in `whisper/cpu/README.md`, `prior.csv`, `pooled.csv` and
`load.json`. The machine was an Apple M5. The decoder uses NEON SDOT
on a packed vocabulary and projections, with a second term for activation
residuals. The encoder uses 512-bit streaming SME. Keep these separate.

**Measured.** On the earlier 64 clips, tiling, packing and fusing the
float encoder reduced full G64 latency from 63.25 to 45.42 ms. The float
teacher sped up too. On a separate timing run of 256 clips, V3 took 50.44
ms. Direct grouped W3A8 took 54.67 ms and G16 went from 55.03 to 105.64
ms. Splitting the scaled *weight* into two integer parts preserved its
value but only matched V3 speed. Loading G64 into per-channel W8A8 took
44.11 ms per clip, with 42 changed transcripts. WER changed from 13.35%
to 13.21%. The paired 95% interval includes zero. Warm-cache model
construction rose from 116.04 to 158.62 ms. Seven similar requests
roughly amortize that extra time.

**Hypothesis.** More partial sums and conversions per output can erase
the integer throughput benefit. Packing, loop order and activation
granularity also changed. To isolate conversion cost, time the same
tiles with precomputed activations while varying group count and include
the full input packing cost in the final comparison.

**Avoid.** Dividing a teacher time from the first run by a latency from
the second. Calling the W8A8 path direct INT3 compute. Treating a fast
mode that merges padded silence as numerically equivalent. Reporting a
256-clip WER as the full LibriSpeech score.

## G1 actors · published CPU case

See `supermimic/cpu/README.md`, `results.csv` and `trials.csv`.

**Measured.** On an M5 using Armv8.2-A + DotProd with one native thread,
the INT3 G64 PyTorch loader took 489.29 μs for Vibed and 209.33 μs for
Joint Muon. Grouped SDOT reduced those continuous-call medians to 124.38
and 86.08 μs. Keep original group scales and expand centered codes to
bytes once. Packed three-bit weights took 180.42 and 108.00 μs but cut
the native arrays from 9.83 to 4.66 MB and from 1.84 to 0.90 MB.
The native FP32 paths were slower than PyTorch. Avoid crediting all
improvements to a language rewrite.

**Choice depends on the workload.** Vibed is a large matrix-vector
workload. With peak-scaled *activations* represented as 128h + l, two
SDOT passes reduced action RMSE from 0.01650 to 0.000134 at 136.71 μs.
This residual path uses more than eight effective activation bits.
For the Transformer, reuse each projection across five positions, then
repeat for the next five. Keep the R/H input order separate from the
H/R readout. The residual path took 131.25 μs. Group is a good starting
point at 86.08 μs. Row W8A8 won on absolute speed at 76.12 μs but had
larger action error. Compare all paths if the memory budget allows.

**Closed loop.** In 40 paired 30-second native MuJoCo LAFAN1 starts, all
paths passed the same 40 Vibed and 32 Transformer starts. Failure times varied. The Transformer file used LAFAN1 calibration.
Keep it separate from the BONES-SEED 12,949-clip study. The eight
failures also occurred with the floating teacher. Do not infer real
robot performance or repeatability on unseen starts from this sample.

**Counterexample to hot-loop extrapolation.** See
`supermimic/cpu/paced.csv`. Sleeping 20 ms before every call, excluding
sleep itself, changed grouped median latency to 1.198 and 0.737 ms.
Original loader medians in that protocol were 2.605 and 2.284 ms.
Vibed packed became competitive with group. The cause could include
frequency, core placement and cache residency. None was isolated.
Use `paced.py` offline on the target. Check Linux HWCAP_ASIMDDP, rebuild
for the board, and measure P95/P99 under its actual workload and power
mode. Never transfer the M5 timing to an Orin module by core count or
clock ratio. Add sensor processing, scheduling and communications before
making any statement about control-loop deadlines.

## Depth Anything V2 Small · published CPU case

See `depth_anything_v2/cpu/README.md`, `results.csv` and `trials.csv`.

**Measured on M5.** The same INT3 G32 file took 399.05 ms per image
with the PyTorch loader, 273.96 ms after switching just attention
to SDPA and 169.80 ms with the native FP32 path. These include image
preparation and output interpolation, excluding decoding and loading.
The last path matched the original loader's correctness on all 2,068
DA-2K pairs. Compute the incremental effect of changing precision against
this optimized FP32 path. Credit the shared gains to the complete runtime,
including scheduling, until separate ablations are available.
The M5 was on AC power and charging. Record power state on each rerun.

**Trade-off.** Repacking 48 projections as per-channel INT8 with dynamic
per-token INT8 activations took 153.68 ms, a further 1.10× over native FP32. ViT block arrays fell from
85.21 to 21.68 MB. It gained 4 pairs and lost 17 against the loader.
On 24 paired maps, median relative L2 drift was 1.18% and the maximum
was 10.53%. The native FP32 maximum was 1.98e−6. Compare full maps
as well as sparse points before adopting a new activation format.

**Transfer.** Match tensor dimensions first. Whisper Tiny and this ViT
share width 384, six heads and a 1,536-wide MLP. Reuse the matrix and
tiled attention primitives while checking CLS, padding masks, LayerScale,
epsilon and intermediate taps. Profile full-resolution convolutions too.
Keep aspect ratio and restore the original resolution on every path.
Time each backend on the same shuffled image set, after warmup, with
other jobs idle. Repeat the checks on a new device.
