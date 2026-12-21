# Vision · residual drift, floating interfaces and true storage

**Published sources.** See `depth_anything_v2/results.csv`, `recipes.json`
and the model README in that directory. DA-2K scores order 2,068 pixel
pairs from 1,033 images. Ties count as errors. The team viewed this benchmark
repeatedly during development. Treat the comparisons as exploratory.

For CPU inference, see [dense map drift and tiled attention](acceleration.md).

## Repeating the pass made things worse

**Archive · early INT3 G64 recipe.** Each pass kept the same 256 COCO
images, 128 sampled patches per image and 15.96 MB storage. Pass one used
an incrementally quantized prefix. Later passes used the previous frozen
student for inputs and new non-overlapping patch positions. All passes refit
four DPT projections on the resulting features.

| Pass | Before refit | After refit | Codes changed vs preceding pass |
|---|---:|---:|---:|
| 1 | 91.15% | 1,889 / 2,068 | n/a |
| 2 | 88.59% | 1,834 / 2,068 | 29.31% |
| 3 | 81.91% | 1,724 / 2,068 | 43.29% |

The second pass lost 88 formerly correct pairs and gained 33. The third
lost 196 and gained 86. Refitting helped each pass locally but failed to
reverse the decline. This was an earlier recipe, separate from released G32.

**Hypotheses.** Cached inputs may go stale as upstream layers change.
Sampling positions also changed. **Next test.** Freeze patch IDs and compare
a sequentially refreshed prefix with a frozen previous prefix. Measure
activation drift at the same positions and count ranking flips on development
images. Save pass one before spending the budget on a second pass.

## A floating interface helps only under some packing choices

**Archive · controlled comparisons.** In the early G64 run, keeping attention
floating and fitting DPT improved 1,889 to 1,908 correct pairs at the cost
of 15.96 to 27.18 MB. Later G32 results with and without DPT refitting were
1,949 vs 1,949 with floating exterior tensors. In the 12.84 MB format they
were 1,950 vs 1,945. Judge the interface with the intended packing active.

**Archive · ordered G64 ablation.** At fixed regularization 0.10 the successive
counts were 1,912 for direct Qronos, 1,913 after bias fitting, 1,924 after
residual correction, 1,941 after stronger discrete search, and 1,942 after
DPT ridge. These are conditional increments in one order. They cannot be
added as independent effects in a different recipe.

**How to transfer.** At a residual sum compare the teacher and student skip
inputs. For a block `y = x + scale * branch(x)`, a mismatch in `x` remains
even with a perfect teacher-branch prediction. Test a correction to the branch
target in the units of the sum. Inspect near-zero scales before division.
Check the sum itself, then the actual image task. In Depth the small floating
interfaces are the four DPT input projections reading blocks 3, 6, 9 and 12.
Use the student's features as regressors and the teacher's projected outputs
as targets. A single final scalar correction cannot recover a lost ordering
if it applies the same strictly increasing map to every pixel.

## Lower bit width produced a larger file

**Published · G32.** The INT3 recipe got 1,950 pairs correct versus 1,922 for
the stronger direct spectral comparison at identical size and 1,968 for FP32.
The INT2 recipe got 1,831 versus 1,581 for direct INT2.

| Full recipe | Packed bytes | Accuracy |
|---|---:|---:|
| INT3 | 12,836,965 | 94.29% |
| INT2 | 14,022,653 | 88.54% |
| Ternary, quadratic | 12,780,325 | 82.79% |
| Ternary, GeoD | 12,780,325 | 81.00% |

**Explanation supported by format.** INT3 packs large exterior tensors into
INT8 and uses compact group scales. INT2 keeps exterior weights and scales
in FP16. The deployed archive determines the ranking. Ternary saves only
56,640 bytes over INT3 in these recipes. The solver ranking here differs
from the Actor results.

**Next test.** Produce a byte breakdown before lowering precision. Compare
the same exterior format and scale precision at each width. Round-trip all
artifacts and evaluate independent predictions. A proxy on unlabeled images
can screen candidate changes but cannot establish DA-2K accuracy.
