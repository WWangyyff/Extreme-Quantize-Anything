"""Prepare LibriSpeech with official single-utterance Whisper preprocessing."""

import io
import json
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch as t
from whisper.audio import N_SAMPLES, log_mel_spectrogram
from whisper.normalizers import EnglishTextNormalizer

t.set_num_threads(4)


def read(b):
    y, sr = sf.read(io.BytesIO(b), dtype="float32")
    assert y.ndim == 1 and sr == 16000
    return y


def segment(y):
    # Split very long utterances at a low-energy boundary between 17 and 27 seconds.
    while len(y) > N_SAMPLES:
        end = min(len(y) - 16000, 27 * 16000)
        start = 17 * 16000
        part = y[start:end]
        scores = np.mean(
            np.square(part[: len(part) // 1600 * 1600].reshape(-1, 1600)), axis=1
        )
        a = start + int(np.argmin(scores)) * 1600 + 800
        yield y[:a]
        y = y[a:]
    yield y


def convert(split):
    t0 = time.perf_counter()
    z = tarfile.open(split + ".tar.gz", "r|gz")
    refs = {}
    blobs = {}
    for f in z:
        if f.name.endswith(".flac"):
            uid = Path(f.name).stem
            assert uid not in blobs
            blobs[uid] = z.extractfile(f).read()
        elif f.name.endswith(".trans.txt"):
            for line in z.extractfile(f).read().decode().splitlines():
                if not line.strip():
                    continue
                uid, text = line.split(" ", 1)
                assert uid not in refs
                refs[uid] = text
    assert set(blobs) == set(refs)
    print(split, len(blobs), time.perf_counter() - t0)
    norm = EnglishTextNormalizer()
    ids = sorted(refs)
    utt = {}
    mels = []
    segs = []
    with ThreadPoolExecutor(5) as pool:
        for j in range(0, len(ids), 32):
            keys = ids[j : j + 32]
            wav = list(pool.map(read, [blobs[k] for k in keys]))
            samples = []
            for k, y in zip(keys, wav):
                parts = list(segment(y))
                utt[k] = dict(dur=len(y) / 16000, ref=norm(refs[k]), parts=len(parts))
                for i, part in enumerate(parts):
                    segs.append([k, i, len(part)])
                    samples.append(
                        t.from_numpy(np.pad(part, (0, N_SAMPLES - len(part))))
                    )
            audio = t.stack(samples).cuda()
            # The official implementation applies dynamic range limiting per utterance.
            mel = t.stack([log_mel_spectrogram(y, 80) for y in audio]).half()
            mels.append(mel.cpu())
    out = t.cat(mels)
    assert out.shape == (len(segs), 80, 3000) and t.isfinite(out).all()
    t.save(out, split + ".pt")
    print(
        "max seconds",
        max(v["dur"] for v in utt.values()),
        "segments",
        len(segs),
        "words",
        sum(len(v["ref"].split()) for v in utt.values()),
        "elapsed",
        time.perf_counter() - t0,
    )
    Path(split + ".json").write_text(json.dumps(dict(utt=utt, segs=segs)))
    if split == "dev-clean":
        speakers = sorted({k.split("-")[0] for k in ids})
        rng = np.random.default_rng(0)
        rng.shuffle(speakers)
        train = [k for k in ids if k.split("-")[0] in speakers[:-8]]
        valid = [k for k in ids if k.split("-")[0] in speakers[-8:]]
        rng.shuffle(train)
        rng.shuffle(valid)
        plan = {
            "train": train[:512],
            "valid": valid[:256],
            "remaining": train[512:] + valid[256:],
        }
        assert len(plan["train"]) == 512 and len(plan["valid"]) == 256
        Path("plan.json").write_text(json.dumps(plan))
    else:
        assert (
            len(utt)
            == {"test-clean": 2620, "test-other": 2939, "dev-other": 2864}[split]
        )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        convert(split)
