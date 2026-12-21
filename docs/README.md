# Extreme Quantize Anything · Interactive demos

**English** · [简体中文](README_zh.md) · [Project](../README.md)

Open **`docs/index.html` in a browser from a local copy**. Keep the folder together. GitHub's file viewer displays the HTML source. All examples are precomputed, with no network requests for models, fonts or data. Use the language button to switch between English and Chinese. To create a single file for sharing, run this from the repository root with Python 3.

```bash
python docs/bundle.py runs/eqa-demo.html
```

### SuperMimic Transformer

[**Watch FP32 vs INT3 in simulation**](https://wwangyyff.github.io/Extreme-Quantize-Anything/?lang=en#transformer) · [**Download INT3 G64 weights**](https://wwangyyff.github.io/Extreme-Quantize-Anything/downloads/supermimic-g1-bones-int3-g64.zip) · [Loading guide](../supermimic/transformer/README.md)

The FP32 teacher (left) and BONES-SEED INT3 Actor (right) start each motion at frame zero from identical states. They independently control their own G1 at 50 Hz in native MuJoCo on CPU with unpacked FP32 weights. The 25 fps replay uses a shared camera pose. Jump to the four chapters at 0 s (jump), 3 s (spin), 7.6 s (squat) and 13.2 s (reach).

These are selected successful examples. The **99.78% return retention** comes from a separate 12,949-clip MuJoCo-Warp simulation benchmark. No hardware tests. Training data includes Motion Data by [Bones Studio](https://bones.studio/). The standalone HTML plays offline and links online for the weight download.

### SuperMimic Vibed

Choose dance, recovery or failed recovery. Drag the timeline or click the speed button for 1×, 0.5× and 0.25× playback. The numbers under the robots show pelvis height in metres.

Four [SuperMimic Vibed](../supermimic/vibed/README.md) policies ran independently from frame zero in native MuJoCo at 50 Hz. The video shows every second control frame at 25 fps with individual follow cameras. We used CPU FP32 inference after unpacking. These are simulated policies, with no hardware test. The 60-second statistics come from a separate MuJoCo-Warp benchmark. No targeted recovery was applied.

| LAFAN1 motion | Reference time | Replay |
|---|---|---|
| dance1_subject2 | 12–20 s | 0–8 s |
| fallAndGetUp1_subject4 | 11–19 s | 8–16 s |
| fallAndGetUp2_subject3 | 12–19 s | 16–23 s |

The last ternary rollout triggered termination at reference time 14.96 s. Its image and height freeze at that point. The README animation excerpts the first two scenes. See [motion and robot sources](../REFERENCES.md#supermimic). No raw trajectories or Vibed weights are bundled.

### Depth

Switch between five photos and the INT3, INT2 and ternary students. Drag the divider or focus it and use the arrow keys. Blind mode randomizes the sides. Guess where the quantized map is or reveal the answer. Replaying a photo is an illustration, not an accuracy test.

### Your own photo

From the repository root, use the [CPU environment](../depth_anything_v2/cpu/README.md). Download [the teacher](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) and the [three G32 archives](https://huggingface.co/wwangyyff/depth-anything-v2-small-lowbit) to `weights/`. Keep the original filenames. Use the ternary file without the GeoD suffix. Skip cloning if the upstream source is already installed.

```bash
python -m pip install -r depth_anything_v2/cpu/requirements.txt
git clone https://github.com/DepthAnything/Depth-Anything-V2.git depth_anything_v2/Depth-Anything-V2-main
python docs/depth_demo.py photo.jpg weights/depth_anything_v2_vits.pth weights/
```

Open `runs/depth-demo/index.html`. This local report embeds **your photo** and all four maps. The default output is replaced on the next run. Use `--out runs/another-scene` to keep both. No GPU or native build is required. Use a normal photo with an aspect ratio between 1:3 and 3:1.

The longest input edge is capped at 1,200 pixels before WebP encoding. All four models receive the same decoded file and the original 518 lower-bound preprocessing. We clip to the teacher's 1st–99th percentile range per photo and apply a square-root curve and Inferno palette to all four maps. These are relative predictions. DA-2K scores refer to a [separate evaluation](../depth_anything_v2/results.csv).

### Speech

The four [Whisper Tiny](../whisper/cpu/README.md) examples use V3 full-mode free decoding on an M5 CPU. Select a clip to compare text, normalized error counts and a waveform envelope derived from 144 RMS windows. The orange “− yet” marks an omission. The reference uses Whisper English normalization. Full-set WER is reported separately for LibriSpeech test-clean and test-other. No audio recordings are included.

### Credits

- [Mountain dog looking at you](https://commons.wikimedia.org/wiki/File:Mountain_dog_looking_at_you.jpg) · Hamoma30 · CC0
- [Shibuya Crossing](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing_2020-04-19_%282%29.jpg) · Asanagi · CC0
- [Cat in front of grass](https://commons.wikimedia.org/wiki/File:Cat_in_front_of_grass.jpg) · Asabae2752 · CC0
- [Yosemite stream](https://commons.wikimedia.org/wiki/File:Yosemite-stream.jpg) · Jon Sullivan · CC0
- [Gyoko Street at night](https://commons.wikimedia.org/wiki/File:Gyoko_Street_at_night.jpg) · 椰子之樹 · Public domain
- [LibriSpeech](https://www.openslr.org/12/) · Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · normalized excerpts and derived energy envelopes
