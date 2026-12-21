# Whisper Tiny on CPU

**English** · [简体中文](README_zh.md) · [Weights and original evaluation](../README.md) · [256-clip results](pooled.csv)

Tested on Apple M5, macOS 26.5.2, native arm64 Python 3.13 and Apple Clang 21. Requires SME with a 512-bit streaming vector length and Apple Accelerate. This implementation targets two multilingual Tiny [INT3 files](https://huggingface.co/wwangyyff/whisper-tiny-int3/tree/main). Check [SHA256SUMS](SHA256SUMS). Verify the ISA on other Arm CPUs. The G1 actors have [their own implementation](../../supermimic/cpu/README.md).

## Choose kernels by workload

1. **Token decoding** consumes only a few vectors per step. Reorder eight three-bit codes into three byte planes on load. Extract with NEON shifts and masks. Encode the main activation and its low-order residual in two signed bytes per element. Combine two SDOT sums and account for the group scale and zero point. Handle the tied vocabulary and its mean correction separately. See [neon.cpp](neon.cpp), [native.cpp](native.cpp) and [projection.py](projection.py).
2. **Parallel encoding** processes many positions together. V3 expands to FP32, packs 32 × 32 tiles and uses SME outer products. Tile attention over 64 queries, fuse residuals, normalization, MLP and layout conversions, and write cross-attention K/V directly. In the earlier [64-clip comparison](prior.csv), full G64 fell from 63.25 to 45.42 ms with unchanged transcripts. The float teacher also fell from 73.37 to 56.20 ms. Layout changes benefit float too.
3. **Change only encoder linear maps and cross-attention K/V precomputation.** Keep the decoder, convolutions, nonlinearities, floating attention products and biases. SME SMOPA accumulates products of signed bytes into INT32. Compare three [integer paths](integer.cpp).
   - `group` keeps the original three-bit codes and scales, subtracts zero points on expansion and quantizes activations to INT8 per group. Every partial sum needs conversion and scaling. G16 was slowest.
   - `split` exploits these files' integer group scales and row factors. Multiply the centered code by the integer scale and express the result as 16h + l. Compute one dot product for each part with the same per-token INT8 activation and scale once after combining. This preserves the mathematical weights and roughly matches V3 speed.
   - `row` requantizes reconstructed INT3 weights to INT8 per output channel on load. Use one activation scale per token and one conversion per output. The file stays INT3. These linear maps run as W8A8.

## Paired full-mode results

| Group | Path | Encoder ms | Total ms | WER | Transcripts changed vs V3 |
|---|---|---:|---:|---:|---:|
| G64 | v3 | 32.52 | 50.44 | 13.35% | 0 |
| G64 | group | 36.93 | 54.67 | 13.25% | 20 |
| G64 | split | 32.40 | 50.21 | 13.49% | 45 |
| G64 | row | 26.33 | 44.11 | 13.21% | 42 |
| G16 | v3 | 32.68 | 55.03 | 13.13% | 0 |
| G16 | group | 84.00 | 105.64 | 13.39% | 16 |
| G16 | split | 32.57 | 54.55 | 13.39% | 46 |
| G16 | row | 26.33 | 48.41 | 13.04% | 46 |

LibriSpeech test-clean and test-other contributed 128 clips each, with 70 speakers and 4,906 words. Single-clip English greedy decoding includes waveform-to-text and fallback, excluding file I/O and loading. PyTorch used 4 threads and the encoder submitted 10 GCD tasks. After two warmups, interleave configurations randomly. Take the median total time of three rounds for [64 clips](summary.csv) and one round for [192 more](extra/summary.csv). Weight times by clip count and pool word errors. Keep this development panel separate from the earlier comparison and full-corpus evaluation. Fast mode merges synthetic silence and retries on repetition. It can alter transcripts.

G64 row made 7 fewer word errors than V3. A paired bootstrap over speakers with 10,000 draws gives a 95% WER difference interval of −0.59 to +0.29 percentage points, insufficient to claim improved accuracy. Resident parameters in the replaced region fell from 33.13 to 8.42 MB with 1.66 MB additional scratch. Process peak memory is unknown. Median [warm-cache initialization](load.json) rose from 116.04 to 158.62 ms. Reuse the instance across requests.

## Run and verify

Install separately here. Place the selected archive under data. Supply a 16 kHz WAV or FLAC up to 30 seconds. The CLI omits timestamps and confidence scores. Serialize calls per instance because buffers are shared.

```bash
python -m pip install -r requirements.txt
sh build4.sh
python check4.py
python run4.py --key g64 --engine row --mode full sample.wav
```

For replication, add both files and [LibriSpeech](https://www.openslr.org/12/) test-clean.tar.gz and test-other.tar.gz. Use a separate checkout. These commands write local transcripts and replace summary tables.

```bash
export TINY_RELEASE="$PWD/data"
export AUDIO_DIR="$PWD/data"
python common.py
(cd extra && python ../common.py)
python check_layers.py
python verify4.py
python compare4.py
python report4.py
python pooled.py
python load4.py
```

The largest relative norm error across [102 matched-input projection checks](layers.json) was below 1.28 × 10⁻⁶. When chained, [K/V relative norm differences](verification.json) reached about 3.90% on synthetic inputs. Reduction order, nonlinear approximations and later rounding can amplify small differences. Check WER on independent decoding.
