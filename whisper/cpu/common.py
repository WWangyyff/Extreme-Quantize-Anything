import os, json, tarfile, io, time
from pathlib import Path
import numpy as np
import torch, whisper, soundfile
from whisper.normalizers import EnglishTextNormalizer
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from packasr import load_pack

torch.set_num_threads(4)
base = Path(os.getenv("AUDIO_DIR", "data")).resolve()
release = Path(os.getenv("TINY_RELEASE", "data")).resolve()
paths = {
    "fp": base / "tiny.pt",
    **{g: release / f"whisper-tiny-int3-{g}.npz" for g in ["g16", "g64"]},
}
opts = whisper.DecodingOptions(
    language="en", task="transcribe", temperature=0, without_timestamps=True, fp16=False
)
normal = EnglishTextNormalizer()
clock = time.perf_counter


def mel(y):
    return whisper.log_mel_spectrogram(torch.from_numpy(whisper.pad_or_trim(y)), 80)


def load(key):
    if key == "fp":
        return whisper.load_model(str(paths[key]), device="cpu").eval()
    return load_pack(paths[key])


def prepare():
    order = json.loads(Path("ids.json").read_text())
    refs = {}
    samples = {}
    for split in sorted(set(s for k, s in order)):
        wanted = {k for k, s in order if split == s}
        with tarfile.open(base / (split + ".tar.gz"), "r|gz") as tar:
            for f in tar:
                if f.name.endswith(".trans.txt"):
                    for line in tar.extractfile(f).read().decode().splitlines():
                        key, txt = line.split(" ", 1)
                        if key in wanted:
                            refs[key] = normal(txt)
                k = Path(f.name).stem
                if k in wanted and f.name.endswith(".flac"):
                    data, sr = soundfile.read(
                        io.BytesIO(tar.extractfile(f).read()), dtype="float32"
                    )
                    assert sr == 16000 and data.ndim == 1
                    samples[k] = data
    assert len(refs) == len(samples) == len(order)
    np.savez("clips.npz", **samples)
    Path("clips.json").write_text(json.dumps([(k, s, refs[k]) for k, s in order]))


def clips():
    with np.load("clips.npz") as d:
        return [
            (k, s, r, d[k]) for k, s, r in json.loads(Path("clips.json").read_text())
        ]


def errors(ref, hyp):
    a, b = ref.split(), normal(hyp).split()
    d = list(range(len(b) + 1))
    for i, x in enumerate(a):
        e = [i + 1]
        for j, y in enumerate(b):
            e.append(min(e[-1] + 1, d[j + 1] + 1, d[j] + (x != y)))
        d = e
    return d[-1], len(a)


def row(k, s, r, y, t, txt, nt):
    err, n = errors(r, txt)
    return dict(
        id=k, split=s, dur=len(y) / 16000, sec=t, text=txt, tokens=nt, err=err, words=n
    )


def summary(rows):
    return [
        round(sum(r["sec"] for r in rows), 4),
        round(100 * sum(r["err"] for r in rows) / sum(r["words"] for r in rows), 3),
        sum(r["tokens"] for r in rows),
    ]


if __name__ == "__main__":
    prepare()
