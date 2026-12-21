# Whisper · INT3 G16 / G64

**English** · [简体中文](README_zh.md) · [Counts and timing](results.csv) · [Small memory and timing](small_costs.json) · [References](../REFERENCES.md) · [Whisper Tiny · M5 CPU acceleration and reproduction](cpu/README.md)

We evaluate OpenAI's multilingual models on English transcription. Each pair reports **word error rate (WER) in percent on LibriSpeech test-clean / test-other, lower is better**. Sizes use decimal MB. Corresponding direct and full files differ by less than 2 KB.

| Model | Teacher WER | Group | Direct Qronos | Full workflow | Teacher → full (MB) |
|---|---|---|---|---|---|
| Tiny | 7.50 / 16.49 | G16 | 9.27 / 19.65 | **8.31 / 18.55** | 75.57 → 18.55 |
| Tiny | 7.50 / 16.49 | G64 | 11.75 / 25.45 | **8.95 / 21.05** | 75.57 → 16.20 |
| Base | 4.99 / 11.85 | G16 | 5.60 / 13.53 | **5.58 / 12.34** | 145.26 → 35.17 |
| Base | 4.99 / 11.85 | G64 | 6.73 / 15.11 | **5.65 / 13.27** | 145.26 → 30.62 |
| Small | 3.37 / 7.48 | G16 | 3.58 / 7.97 | **3.39 / 7.71** | 483.62 → 114.79 |
| Small | 3.37 / 7.48 | G64 | 128.61 / 202.02 | **3.59 / 7.94** | 483.62 → 99.44 |

The Small G64 baseline repeatedly inserted words. On clean / other it inserted 43,314 / 71,823 words and hit the decoding length limit on 542 / 736 segments. WER can exceed 100%. This failure applies to the specific recipe tested. **G16** provides the comparison with matched regularization.

### Calibration and evaluation

1. Select 512 dev-clean utterances deterministically, about 58.45 minutes or 513 segments. Generate pseudo transcripts separately with each teacher. Calibration uses audio and teacher tokens. Reference transcripts are for scoring only.
2. Quantize the encoder, decoder, self-attention, cross-attention and tied vocabulary. Feed the teacher and student matching token prefixes. Pair student activations with teacher outputs. Direct Qronos keeps the original biases. Full calibration corrects residuals, fits codes, group scales and available biases, and subtracts and stores a per-channel vocabulary mean.
3. Pack convolutions and positions in INT8, retaining floating biases and normalization. After packing, take each model's four highest-scoring tokens per position and fit the final decoder LayerNorm scale and bias to their relative logit differences in closed form.
4. Reload and decode independently in English with temperature 0, no timestamps and batches of 32. Split audio longer than 30 seconds at low-energy boundaries. Reassemble segments before applying Whisper's English normalizer. Evaluate all 2,620 clean and 2,939 other utterances. WER = (substitutions + deletions + insertions) / reference words.

We transferred [fixed recipes](recipes.json) from Tiny to Base and Small. Both G16 runs use regularization 0.10. G64 uses 0.03 for direct Qronos and 0.10 for the full workflow. The G64 difference includes both changes. On an RTX 4090, Small took 79.0 / 51.0 s for full G16 / G64 and 37.8 / 37.3 s for direct Qronos. Pseudo transcripts took another 10.3 s and first compilation 1.6 s. Peak PyTorch allocation was about 12.36 GiB for all four. In the [Small measurements](small_costs.json), `s16/s64` are full and `q16/q64` are direct. The CSV reports decode time and peak allocated bytes.

### Usage

Use a separate Python 3.12 environment here. Preprocessing, calibration and batch evaluation require CUDA. Full calibration also needs nvcc. Place [LibriSpeech](https://www.openslr.org/12/) `dev-clean.tar.gz`, `test-clean.tar.gz` and `test-other.tar.gz` here. Download official multilingual `tiny.pt`, `base.pt` or `small.pt` as needed. This example uses Small.

```bash
python -m pip install -r requirements.txt
python -c "import whisper; whisper.load_model('small', device='cpu', download_root='.')"
python data.py dev-clean test-clean test-other
python select_asr.py
python run.py small
python transcribe_one.py runs/small/full16.npz sample.wav --device cpu
```

Select `--method q16|full16|q64|full64` to run one recipe. Use `--stage quantize` or `--stage evaluate` for individual stages. Choose a fresh `--output` for another run. The standalone example accepts 16 kHz WAV or FLAC. Run `python packasr.py` to check bit packing on CPU.
