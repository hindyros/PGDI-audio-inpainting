# PGDI — Phoneme-Guided Diffusion Inpainting for Speech Restoration

Implementation of **PGDI** ([arxiv 2508.08890](https://arxiv.org/html/2508.08890v1)) for audio inpainting, focused on **network connectivity loss** (VoIP packet drops, WebRTC disconnections).

PGDI reconstructs missing speech segments up to **1 second** while preserving speaker identity, prosody, and acoustic environment using diffusion models with dual guidance.

---

## Architecture Overview

```
Audio with gap ─► Mel Spectrogram ─► [Noisy Mel; Masked Mel] ─► DiT/UNet
                                                                      │
                                    Timestep Embedding ───────────────┤
                                    WavLM Speech Embedding ────────── ┤  (UNet only)
                                                                      │
                    Classifier-Free Guidance (w1) ◄───── Noise Pred ◄─┘
                    Phoneme/ASR Guidance (w2)      ◄──── CTC Loss (t ≤ 200)
                                                                      │
                                                              Vocoder (HiFi-GAN)
                                                                      │
                                                          Restored Waveform
```

**Two backbone options (DiT outperforms UNet per paper):**
- **DiT**: Diffusion Transformer with adaLN-Zero — no external speaker embedding needed
- **UNet**: Ho et al. style with WavLM speech conditioning

---

## Network Loss Simulation

This repo targets **connectivity loss** specifically:

| Pattern | Description | Gap Size |
|---|---|---|
| `burst_20ms` | Single RTP packet drop | 20ms |
| `burst_60ms` | 3 consecutive packet drops | 60ms |
| `random_5pct` | 5% random packet loss (typical network) | variable |
| `random_15pct` | 15% packet loss (poor network) | variable |
| `gap_Xs` | Fixed contiguous gap | 0.1–1.0s |

Bursty loss uses the **Gilbert-Elliott two-state Markov model** matching real VoIP behavior.

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Smoke test (no GPU needed)
python scripts/quick_test.py

# 3. Generate synthetic sample data
python scripts/generate_samples.py

# 4. Download LibriSpeech (paper's training data, ~6GB for 100h subset)
python data/prepare_data.py --task librispeech \
    --output_dir data/librispeech \
    --splits train-clean-100

# 5. Train DiT model (recommended)
python training/train.py --config configs/dit_config.yaml

# 6. Train UNet model (alternative)
python training/train.py --config configs/unet_config.yaml
```

---

## Inference

```bash
# Inpaint a gap in audio (without transcript)
python inference/inpaint.py \
    --checkpoint checkpoints/dit_step1000000.pt \
    --audio path/to/audio.wav \
    --gap_start 1.5 \
    --gap_duration 0.5 \
    --output output/restored.wav

# With transcript (enables phoneme guidance — better intelligibility)
python inference/inpaint.py \
    --checkpoint checkpoints/dit_step1000000.pt \
    --audio path/to/audio.wav \
    --gap_start 1.5 \
    --gap_duration 0.5 \
    --transcript "the quick brown fox" \
    --w1 1.0 \
    --w2 1.0 \
    --output output/restored.wav
```

---

## Training Data

### Paper Dataset (Recommended)
- **LibriSpeech train-clean-100 + train-clean-360** (~460 hours total)
- Download: `python data/prepare_data.py --task librispeech --splits train-clean-100 train-clean-360`

### Synthetic Data (for testing)
- Generated speech-like signals with formant filtering
- Run: `python scripts/generate_samples.py`
- Produces 20 clean + corrupted pairs with various loss patterns

### Your Own Data
Any audio dataset works. Build a manifest:
```bash
python data/prepare_data.py --task manifest \
    --audio_dir /path/to/your/audio \
    --output data/manifests/train.json
```

Manifest format:
```json
[
  {"audio_path": "/path/to/file.wav", "duration": 4.2, "text": "optional transcript"},
  ...
]
```

---

## Evaluation Metrics (Per Paper)

| Metric | Description | With Transcript |
|---|---|---|
| WER | Word Error Rate | Yes |
| SpeechBLEU | Content preservation | Yes |
| MCD | Mel-Cepstral Distortion | No |
| LogF0-MSE | Pitch accuracy | No |
| PESQ | VoIP perceptual quality | No |
| STOI | Speech intelligibility | No |

---

## Key Hyperparameters (Paper Settings)

| Parameter | Value |
|---|---|
| Sample rate | 16,000 Hz |
| n_fft / hop | 640 / 160 samples |
| Mel bins | 80 (20 Hz – 8 kHz) |
| Diffusion steps T | 1,000 |
| Batch size | 32 |
| Learning rate | 2×10⁻⁴ (Adam) |
| Training steps | 5,000,000 |
| CFG dropout prob | 0.2 |
| Phoneme guidance start | t ≤ 200 |

---

## Project Structure

```
PGDI-audio-inpainting/
├── configs/
│   ├── dit_config.yaml        # DiT backbone (recommended)
│   └── unet_config.yaml       # UNet backbone
├── data/
│   ├── dataset.py             # PyTorch dataset with masking
│   ├── prepare_data.py        # LibriSpeech download + manifest tools
│   └── samples/               # Generated sample data
├── models/
│   ├── dit.py                 # DiT backbone (adaLN-Zero)
│   ├── unet.py                # UNet backbone (WavLM conditioning)
│   └── hifigan.py             # HiFi-GAN vocoder wrapper
├── modules/
│   ├── diffusion.py           # DDPM forward/reverse process + inpainting
│   ├── guidance.py            # CFG + phoneme guidance + gradient normalization
│   ├── masking.py             # Gap masker + packet loss masker (Gilbert-Elliott)
│   └── mel_spectrogram.py     # Mel processing (log + normalize to [-1,1])
├── training/
│   ├── train.py               # Main training loop
│   └── losses.py              # MSE noise loss
├── inference/
│   └── inpaint.py             # Full inference pipeline
├── evaluation/
│   └── metrics.py             # WER, MCD, LogF0-MSE, PESQ, STOI
└── scripts/
    ├── quick_test.py          # Smoke test (no checkpoint needed)
    └── generate_samples.py    # Generate synthetic training data
```

---

## Citation

```bibtex
@article{pgdi2025,
  title={PGDI: Phoneme-Guided Diffusion Inpainting for Speech Restoration},
  journal={arXiv preprint arXiv:2508.08890},
  year={2025},
}
```
