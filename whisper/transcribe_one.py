"""Offline inference from one packed multilingual Whisper checkpoint. No teacher is loaded."""

import argparse
from pathlib import Path

import numpy as np
import soundfile
import torch
from packasr import load_pack

import whisper


def split_audio(y):
    """Match the long-utterance handling used in evaluation."""
    rate = 16000
    while len(y) > 30 * rate:
        start = 17 * rate
        end = min(len(y) - rate, 27 * rate)
        frame = y[start:end]
        energy = np.square(frame[: len(frame) // 1600 * 1600].reshape(-1, 1600)).mean(1)
        k = start + int(energy.argmin()) * 1600 + 800
        yield y[:k]
        y = y[k:]
    yield y


@torch.inference_mode()
def transcribe(model, audio, language="en", device="cpu"):
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Empty or invalid samples")
    use_half = torch.device(device).type == "cuda"
    opts = whisper.DecodingOptions(
        language=language,
        task="transcribe",
        temperature=0,
        without_timestamps=True,
        fp16=use_half,
    )
    texts = []
    for y in split_audio(audio):
        signal = torch.from_numpy(whisper.pad_or_trim(y)).to(device)
        mel = whisper.log_mel_spectrogram(signal, model.dims.n_mels)
        if use_half:
            mel = mel.half()
        texts.append(whisper.decode(model, mel, opts).text.strip())
    return " ".join(texts)


def read_audio(path):
    y, sr = soundfile.read(path, dtype="float32", always_2d=True)
    if sr != 16000:
        raise ValueError("Please supply 16 kHz WAV or FLAC.")
    return y.mean(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--language", default="en")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    opt = ap.parse_args()
    if opt.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    net = load_pack(opt.archive).to(opt.device)
    print(transcribe(net, read_audio(opt.audio), opt.language, opt.device))
