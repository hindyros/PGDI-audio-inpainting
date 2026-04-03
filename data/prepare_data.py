"""
Data preparation scripts:
1. Download LibriSpeech (train-clean-100 + train-clean-360) — paper's training data
2. Build JSON manifests
3. Generate synthetic network-loss samples for testing/debugging
4. (Optional) Download VoiceBank-DEMAND for voip-noise evaluation

Usage:
    python data/prepare_data.py --task librispeech --output_dir data/librispeech
    python data/prepare_data.py --task synthetic --output_dir data/samples --n_samples 100
    python data/prepare_data.py --task manifest --audio_dir data/librispeech --output data/manifests/train.json
"""

import os
import json
import argparse
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import List, Dict
import torch
import torchaudio


def download_librispeech(output_dir: str, splits: List[str] = ["train-clean-100", "train-clean-360"]):
    """
    Download LibriSpeech using torchaudio.
    ~6GB for train-clean-100, ~23GB for train-clean-360.
    """
    os.makedirs(output_dir, exist_ok=True)
    for split in splits:
        print(f"Downloading LibriSpeech {split}...")
        dataset = torchaudio.datasets.LIBRISPEECH(output_dir, url=split, download=True)
        print(f"  {len(dataset)} utterances downloaded.")
    print("LibriSpeech download complete.")


def build_librispeech_manifest(
    audio_dir: str,
    output_path: str,
    split: str = "train-clean-100",
):
    """Build JSON manifest from LibriSpeech directory structure."""
    root = Path(audio_dir) / "LibriSpeech" / split
    if not root.exists():
        print(f"Directory not found: {root}")
        return

    samples = []
    for trans_file in sorted(root.rglob("*.trans.txt")):
        # Read transcripts
        transcripts = {}
        with open(trans_file) as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) == 2:
                    transcripts[parts[0]] = parts[1]

        # Find matching FLAC files
        for audio_file in sorted(trans_file.parent.glob("*.flac")):
            utt_id = audio_file.stem
            info = sf.info(str(audio_file))
            duration = info.duration
            samples.append({
                "audio_path": str(audio_file),
                "duration": round(duration, 3),
                "text": transcripts.get(utt_id, ""),
                "speaker_id": utt_id.split("-")[0],
            })

    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(samples, f, indent=2)
    print(f"Manifest saved: {output_path} ({len(samples)} samples)")


def generate_synthetic_speech(
    output_dir: str,
    n_samples: int = 50,
    sample_rate: int = 16000,
    duration_range: tuple = (2.0, 6.0),
):
    """
    Generate synthetic speech-like audio for quick testing.
    Uses filtered noise + pitch variation to approximate speech formants.
    NOT real speech — for pipeline testing only.
    """
    os.makedirs(output_dir, exist_ok=True)
    samples = []

    for i in range(n_samples):
        duration = np.random.uniform(*duration_range)
        n_samples_audio = int(duration * sample_rate)

        # Simulate speech with voiced/unvoiced segments
        audio = _synthesize_speech_like(n_samples_audio, sample_rate)
        audio = audio / (np.abs(audio).max() + 1e-8) * 0.9  # normalize

        filename = output_dir + f"/synthetic_{i:04d}.wav"
        sf.write(filename, audio, sample_rate)

        samples.append({
            "audio_path": filename,
            "duration": round(duration, 3),
            "text": "",
            "speaker_id": f"synthetic_{i % 10}",
        })

    print(f"Generated {n_samples} synthetic samples in {output_dir}")
    return samples


def _synthesize_speech_like(n_samples: int, sr: int = 16000) -> np.ndarray:
    """
    Synthesize speech-like signal using:
    - Fundamental frequency modulation (100-300 Hz pitch variation)
    - Formant filtering (F1, F2, F3 resonances)
    - Voiced/unvoiced alternation
    - Amplitude envelope (mimics syllable rhythm)
    """
    t = np.linspace(0, n_samples / sr, n_samples)

    # Slowly varying fundamental frequency (prosody)
    f0 = 150 + 50 * np.sin(2 * np.pi * 0.5 * t) + 20 * np.random.randn(n_samples).cumsum() * 0.001
    f0 = np.clip(f0, 80, 300)

    # Voiced signal: sawtooth wave at f0
    phase = np.cumsum(f0 / sr)
    voiced = 2 * (phase % 1) - 1  # sawtooth

    # Unvoiced signal: white noise
    unvoiced = np.random.randn(n_samples) * 0.3

    # Voiced/unvoiced alternation (phoneme-like ~100ms segments)
    segment_len = int(0.08 * sr)  # ~80ms segments
    voicing = np.zeros(n_samples)
    for j in range(0, n_samples, segment_len):
        if np.random.rand() > 0.35:  # ~65% voiced
            voicing[j: j + segment_len] = 1.0

    signal = voicing * voiced + (1 - voicing) * unvoiced

    # Simple formant filter (bandpass around F1, F2)
    from scipy.signal import butter, filtfilt
    b1, a1 = butter(2, [700 / (sr / 2), 900 / (sr / 2)], btype="band")
    b2, a2 = butter(2, [1800 / (sr / 2), 2200 / (sr / 2)], btype="band")
    signal = 0.6 * filtfilt(b1, a1, signal) + 0.4 * filtfilt(b2, a2, signal)

    # Amplitude envelope (syllable rhythm ~4-6 Hz)
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 5.0 * t + np.random.rand() * 2 * np.pi)
    signal *= envelope

    return signal.astype(np.float32)


def generate_network_loss_samples(
    clean_dir: str,
    output_dir: str,
    loss_patterns: List[str] = ["burst_20ms", "burst_60ms", "random_5pct", "random_15pct"],
    sample_rate: int = 16000,
):
    """
    Apply network loss patterns to clean audio files.
    Creates corrupted+clean pairs for supervised evaluation.
    """
    os.makedirs(output_dir, exist_ok=True)
    clean_files = list(Path(clean_dir).glob("*.wav")) + list(Path(clean_dir).glob("*.flac"))

    pairs = []
    for audio_path in clean_files:
        waveform, sr = sf.read(str(audio_path), dtype="float32")
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        if sr != sample_rate:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(sample_rate, sr)
            waveform = resample_poly(waveform, sample_rate // g, sr // g).astype(np.float32)

        for pattern in loss_patterns:
            corrupted = _apply_network_loss(waveform, sample_rate, pattern)
            out_name = f"{audio_path.stem}_{pattern}.wav"
            out_path = str(Path(output_dir) / out_name)
            sf.write(out_path, corrupted, sample_rate)
            pairs.append({
                "clean": str(audio_path),
                "corrupted": out_path,
                "pattern": pattern,
            })

    pairs_path = str(Path(output_dir) / "network_loss_pairs.json")
    with open(pairs_path, "w") as f:
        json.dump(pairs, f, indent=2)
    print(f"Network loss pairs saved: {pairs_path}")
    return pairs


def _apply_network_loss(
    audio: np.ndarray,
    sr: int,
    pattern: str,
) -> np.ndarray:
    """Apply specified network loss pattern to audio."""
    corrupted = audio.copy()
    packet_samples = int(0.02 * sr)  # 20ms RTP packets

    if pattern == "burst_20ms":
        # Single 20ms burst loss at random position
        start = np.random.randint(sr // 4, len(audio) - sr // 4)
        corrupted[start: start + packet_samples] = 0.0

    elif pattern == "burst_60ms":
        # Three consecutive 20ms packets lost
        start = np.random.randint(sr // 4, len(audio) - sr // 4)
        corrupted[start: start + 3 * packet_samples] = 0.0

    elif pattern == "random_5pct":
        # 5% random packet loss
        n_packets = len(audio) // packet_samples
        for i in range(n_packets):
            if np.random.rand() < 0.05:
                corrupted[i * packet_samples: (i + 1) * packet_samples] = 0.0

    elif pattern == "random_15pct":
        # 15% random packet loss (poor network)
        n_packets = len(audio) // packet_samples
        for i in range(n_packets):
            if np.random.rand() < 0.15:
                corrupted[i * packet_samples: (i + 1) * packet_samples] = 0.0

    elif pattern.startswith("gap_"):
        # Fixed-size gap (e.g., "gap_0.5s")
        gap_sec = float(pattern.split("_")[1].replace("s", ""))
        gap_samples = int(gap_sec * sr)
        start = np.random.randint(sr // 4, max(sr // 4 + 1, len(audio) - gap_samples - sr // 4))
        corrupted[start: start + gap_samples] = 0.0

    return corrupted


def build_manifest_from_dir(audio_dir: str, output_path: str, extensions: List[str] = [".wav", ".flac", ".mp3"]):
    """Build a manifest from any directory of audio files."""
    audio_files = []
    for ext in extensions:
        audio_files.extend(Path(audio_dir).rglob(f"*{ext}"))

    samples = []
    for audio_path in sorted(audio_files):
        try:
            info = sf.info(str(audio_path))
            duration = info.duration
            samples.append({
                "audio_path": str(audio_path),
                "duration": round(duration, 3),
                "text": "",
            })
        except Exception as e:
            print(f"Skipping {audio_path}: {e}")

    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(samples, f, indent=2)
    print(f"Manifest saved: {output_path} ({len(samples)} samples)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["librispeech", "synthetic", "manifest", "network_loss"], required=True)
    parser.add_argument("--output_dir", type=str, default="data/samples")
    parser.add_argument("--audio_dir", type=str, default=None)
    parser.add_argument("--output", type=str, default="data/manifests/train.json")
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--splits", nargs="+", default=["train-clean-100"])
    args = parser.parse_args()

    if args.task == "librispeech":
        download_librispeech(args.output_dir, splits=args.splits)
        for split in args.splits:
            manifest_out = f"data/manifests/{split}.json"
            build_librispeech_manifest(args.output_dir, manifest_out, split)

    elif args.task == "synthetic":
        samples = generate_synthetic_speech(args.output_dir, n_samples=args.n_samples)
        manifest_out = str(Path(args.output_dir) / "manifest.json")
        with open(manifest_out, "w") as f:
            json.dump(samples, f, indent=2)
        print(f"Synthetic manifest: {manifest_out}")

    elif args.task == "manifest":
        build_manifest_from_dir(args.audio_dir, args.output)

    elif args.task == "network_loss":
        generate_network_loss_samples(args.audio_dir, args.output_dir)
