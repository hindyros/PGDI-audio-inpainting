"""
Generate synthetic sample data for testing the PGDI pipeline.
Produces speech-like audio + corrupted versions with network loss patterns.
Run this first to verify your installation works end-to-end.

Usage:
    python scripts/generate_samples.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import soundfile as sf
from pathlib import Path
from data.prepare_data import generate_synthetic_speech, generate_network_loss_samples


def main():
    base = Path(__file__).parent.parent / "data"

    # 1. Generate clean synthetic speech
    clean_dir = str(base / "samples" / "clean")
    print("Generating synthetic speech samples...")
    samples = generate_synthetic_speech(
        output_dir=clean_dir,
        n_samples=20,
        sample_rate=16000,
        duration_range=(2.0, 5.0),
    )

    # 2. Apply network loss patterns
    corrupted_dir = str(base / "samples" / "corrupted")
    print("\nApplying network loss patterns...")
    generate_network_loss_samples(
        clean_dir=clean_dir,
        output_dir=corrupted_dir,
        loss_patterns=["burst_20ms", "burst_60ms", "random_5pct", "gap_0.5s"],
    )

    # 3. Create manifests
    manifests_dir = base / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    import json
    all_clean = list(Path(clean_dir).glob("*.wav"))
    split = int(len(all_clean) * 0.8)
    train_samples = [{"audio_path": str(p), "duration": _get_duration(p), "text": ""} for p in all_clean[:split]]
    val_samples = [{"audio_path": str(p), "duration": _get_duration(p), "text": ""} for p in all_clean[split:]]

    with open(manifests_dir / "train.json", "w") as f:
        json.dump(train_samples, f, indent=2)
    with open(manifests_dir / "val.json", "w") as f:
        json.dump(val_samples, f, indent=2)

    print(f"\nDone!")
    print(f"  Clean samples: {clean_dir} ({len(all_clean)} files)")
    print(f"  Corrupted samples: {corrupted_dir}")
    print(f"  Train manifest: {manifests_dir / 'train.json'} ({len(train_samples)} samples)")
    print(f"  Val manifest: {manifests_dir / 'val.json'} ({len(val_samples)} samples)")
    print(f"\nNext steps:")
    print(f"  1. For real data: python data/prepare_data.py --task librispeech --output_dir data/librispeech")
    print(f"  2. To train:      python training/train.py --config configs/dit_config.yaml")


def _get_duration(path):
    import soundfile as sf
    info = sf.info(str(path))
    return round(info.duration, 3)


if __name__ == "__main__":
    main()
