"""Multilingual Whisper storage and greedy utterance-level evaluation. English, no timestamps."""

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import jiwer
import numpy as np
import torch as t
from whisper.model import ModelDimensions, Whisper
from whisper.normalizers import EnglishTextNormalizer

import whisper

t.set_num_threads(4)
t.backends.cuda.matmul.allow_tf32 = False
t.backends.cudnn.allow_tf32 = False
out = Path(os.environ.get("WHISPER_RUNS", "runs"))
out.mkdir(parents=True, exist_ok=True)
emb = "decoder.token_embedding.weight"
pos = "encoder.positional_embedding"


def model_fn(name="fp", dev="cuda"):
    if name == "fp":
        ck = t.load(
            os.environ.get("WHISPER_CHECKPOINT", "small.pt"),
            map_location="cpu",
            weights_only=True,
        )
        m = Whisper(ModelDimensions(**ck["dims"]))
        m.load_state_dict(ck["model_state_dict"], strict=True)
    else:
        from packasr import load_pack

        m = load_pack(out / (name + ".npz"))
    return m.eval().to(dev)


def now():
    t.cuda.synchronize()
    return time.perf_counter()


@lru_cache(None)
def index(split):
    if split == "train" and Path("train_audio.json").exists():
        meta = json.loads(Path("train_audio.json").read_text())
        mel = t.load("train_audio.pt", map_location="cpu", weights_only=True, mmap=True)
        return meta, meta["keys"], mel
    folder = "dev-clean" if split in ("train", "valid", "remaining") else split
    meta = json.loads(Path(folder + ".json").read_text())
    utt = meta["utt"]
    if folder == "dev-clean":
        keys = json.loads(Path("plan.json").read_text())[split]
    else:
        keys = sorted(utt)
    if folder == "dev-other":
        np.random.default_rng(0).shuffle(keys)
    if (
        folder in ("test-clean", "test-other", "dev-other")
        and Path("dev-clean.json").is_file()
    ):
        train = json.loads(Path("dev-clean.json").read_text())["utt"]
        assert not set(k.split("-")[0] for k in train) & set(
            k.split("-")[0] for k in keys
        )
    mel = t.load(folder + ".pt", map_location="cpu", weights_only=True, mmap=True)
    return meta, keys, mel


def data(split, limit=None):
    meta, keys, mel = index(split)
    allow = set(keys[:limit])
    order = [i for i, (k, j, d) in enumerate(meta["segs"]) if k in allow]
    order.sort(key=lambda i: meta["segs"][i][2])
    return [meta["segs"][i] for i in order], mel[order]


options = whisper.DecodingOptions(
    language="en", task="transcribe", temperature=0, without_timestamps=True, fp16=True
)


@t.inference_mode()
def predict(m, mel):
    return whisper.decode(m, mel, options)


def edit(ref, hyp):
    d = jiwer.process_words(ref, hyp)
    return (
        d.substitutions,
        d.deletions,
        d.insertions,
        d.hits + d.substitutions + d.deletions,
    )


@t.inference_mode()
def main(name, split, limit=None, batch=32, store=True, verbose=True):
    ident = f"{name}_{split}" + (f"_{limit}" if limit else "")
    filename = out / (ident + ".json")
    if store and filename.exists():
        loaded = json.loads(filename.read_text())
        assert loaded["batch"] == batch
        print("prior", ident, loaded["wer"])
        return loaded
    meta, keys, _ = index(split)
    segs, mel = data(split, limit)
    norm = EnglishTextNormalizer()
    m = model_fn(name)
    t.cuda.reset_peak_memory_stats()
    t0 = now()
    pieces = []
    for i, mb in enumerate(mel.split(batch)):
        pred = predict(m, mb.cuda())
        for rec, (uid, j, d) in zip(pred, segs[i * batch :]):
            pieces.append(
                dict(id=uid, segment=j, tokens=list(rec.tokens), text=rec.text)
            )
        if i % 20 == 19 and verbose:
            print(ident, len(pieces), round(now() - t0, 1))
    sec = now() - t0
    assert len(pieces) == len(segs)
    if split == "train":
        item = dict(
            name=name, split=split, segments=pieces, seconds=sec, batch=batch, wer=None
        )
        print(
            ident,
            len(pieces),
            "pseudo tokens",
            sum(len(r["tokens"]) for r in pieces),
            "seconds",
            sec,
        )
    else:
        trans = {}
        for v in pieces:
            trans.setdefault(v["id"], {})[v["segment"]] = v["text"]
        rows = []
        for uid in keys[:limit]:
            ref = meta["utt"][uid]["ref"]
            pieces0 = trans[uid]
            assert len(pieces0) == meta["utt"][uid]["parts"]
            text = " ".join(pieces0[j] for j in range(len(pieces0)))
            hyp = norm(text)
            s, d, i, n = edit(ref, hyp)
            rows.append([uid, s, d, i, n, hyp])
        S, D, I, N = np.array([v[1:5] for v in rows]).sum(0).tolist()
        wer = 100 * (S + D + I) / N
        over = sum(len(v["tokens"]) >= 224 for v in pieces)
        item = dict(
            name=name,
            split=split,
            utterances=len(rows),
            sub=S,
            delete=D,
            insert=I,
            words=N,
            wer=wer,
            batch=batch,
            peak=t.cuda.max_memory_allocated(),
            maxlen=over,
            seconds=sec,
            rows=rows,
        )
        print(
            ident,
            "WER",
            round(wer, 4),
            S,
            D,
            I,
            N,
            "time",
            round(sec, 2),
            "length limit",
            over,
            flush=True,
        )
    if store:
        filename.with_suffix(".tmp").write_text(json.dumps(item, ensure_ascii=False))
        filename.with_suffix(".tmp").replace(filename)
    return item


if __name__ == "__main__":
    for name in sys.argv[2:]:
        main(name, sys.argv[1])
