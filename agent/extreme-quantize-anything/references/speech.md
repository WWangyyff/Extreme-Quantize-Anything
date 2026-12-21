# Speech · diagnose free decoding before trusting a local fit

**Published sources.** See `whisper/results.csv`, `whisper/recipes.json`,
`whisper/small_costs.json` and the Whisper README. All pairs below are
clean / other WER in percent. Lower is better. Distinguish full LibriSpeech
test sets from smaller exploratory development sets.

## Catastrophic insertion loops

**Published · multilingual Small, test sets.**

| INT3 recipe | Direct Qronos | Full | Regularization, direct / full |
|---|---:|---:|---:|
| G64 | 128.61 / 202.02 | 3.59 / 7.94 | 0.03 / 0.10 |
| G16 | 3.58 / 7.97 | 3.39 / 7.71 | 0.10 / 0.10 |

The teacher scored 3.37 / 7.48. Direct G64 inserted 43,314 / 71,823 words
and hit the length cap on 542 / 736 segments. WER divides substitutions,
deletions and insertions by reference words, so it can exceed 100%.
The G64 gap combines workflow and regularization changes. G16 removes that
particular confounder while retaining several workflow differences.

**Hypotheses.** A small change in a stop-token margin may trigger long
repetitions. A different damping choice or an input normalization problem
could also affect decoding. The aggregate counts do not identify the cause.

**Next test, in order of cost.**

1. Decode the same short development clips from the reloaded teacher and
   student. Check language, timestamps, tokenizer, padding, tied weights,
   text normalizer, stopping rules and segment reassembly.
2. At the first divergent token replay the identical prefix. Compare top
   candidates, stop-token margin and hidden states before and after final
   normalization. Separately inspect free decoding after divergence.
3. Repeat direct G64 with regularization 0.10 on the same calibration IDs.
   If it still fails, restore the vocabulary, then the decoder, one at a time.
   Preserve embedding/output sharing. Track insertions, cap hits and WER.
   A shorter length limit can hide loops while increasing deletions.

## How the full recipe uses supervision

**Published.** Each teacher generated prefixes for 512 unlabeled dev-clean
utterances. Both models saw the same tokens during fitting. Inside the network,
student activations paired with teacher targets. The workflow corrected
residuals and stored the tied vocabulary's channel mean. With packing active,
concatenate each model's top four tokens at a position, retaining duplicates
as in `whisper/post_asr.py`. Fit the final
decoder LayerNorm scale and bias against relative candidate scores. A common
logit shift leaves the greedy choice unchanged. Evaluate by independent
decoding with no teacher prefixes.

For G16 the Tiny direct and full scores were 9.27 / 19.65 and 8.31 / 18.55.
Base scored 5.60 / 13.53 and 5.58 / 12.34. The near tie on Base clean makes
the second split particularly informative. For Small the full G16 file
takes 114.79 MB versus 99.44 MB for G64. Quantization took 79.0 vs 51.0 s
on the recorded 4090, excluding pseudo-label generation and compilation.
The CSV timing column is decoding time.

## When the fix was insufficient

**Archive · Tiny.** On the full test sets adding only the last LayerNorm
fit to direct compact INT3 G16 changed 9.27 / 19.65 to 9.26 / 19.10.
The full recipe reached 8.31 / 18.55. In compact INT4 G64 the full recipe
helped clean but hurt other slightly, from 8.04 / 17.51 to 7.85 / 17.63.
Report both outcomes.

**Archive · separate development diagnostic.** On 256 clean and 512 other
utterances, compact G16 at regularization 0.10 gave the following WER.

| Body / tied vocabulary | Direct | Full |
|---|---:|---:|
| INT3 / INT3 | unlisted | 8.91 / 17.21 |
| INT2 / INT2 | 174.41 / 231.13 | 13.44 / 30.58 |
| INT2 / INT3 | 143.37 / 189.04 | 12.04 / 30.77 |
| Ternary / ternary | 167.81 / 153.91 | 40.44 / 69.43 |
| Ternary / INT3 | 176.93 / 154.39 | 32.85 / 70.04 |

**Conclusion.** Huge gains over a collapsed baseline can still miss a usable
quality target. Raising vocabulary precision alone improved the clean split
but left the harder split slightly worse in both low-bit comparisons.
These exploratory rows do not establish test performance for released weights.
