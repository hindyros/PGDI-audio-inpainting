"""
Quick smoke test — verifies all core components import and run
without a full model checkpoint. No GPU required.

Usage:
    python scripts/quick_test.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np


def test_mel_processor():
    from modules.mel_spectrogram import MelSpectrogramProcessor
    proc = MelSpectrogramProcessor()
    waveform = torch.randn(1, 16000)  # 1 second
    mel = proc(waveform)
    assert mel.shape == (1, 80, 101), f"Unexpected mel shape: {mel.shape}"
    assert mel.min() >= -1.01 and mel.max() <= 1.01, "Mel not normalized to [-1, 1]"
    print(f"  MelProcessor: OK — shape {mel.shape}")


def test_masking():
    from modules.masking import GapMasker, PacketLossMasker
    mel = torch.randn(80, 200)

    masker = GapMasker()
    masked, mask = masker(mel, gap_seconds=0.3)
    assert masked.shape == mel.shape
    assert mask.shape == (1, 200)
    assert (mask == 0).sum() > 0, "No frames were masked"
    print(f"  GapMasker: OK — {int((mask==0).sum())} frames masked")

    pkt_masker = PacketLossMasker(loss_rate=0.1)
    masked_pkt, mask_pkt = pkt_masker(mel)
    print(f"  PacketLossMasker: OK — {int((mask_pkt==0).sum())} frames masked")


def test_diffusion():
    from modules.diffusion import DiffusionProcess
    diff = DiffusionProcess(num_timesteps=100)
    x0 = torch.randn(2, 80, 100)
    t = torch.randint(0, 100, (2,))
    xt = diff.q_sample(x0, t)
    assert xt.shape == x0.shape
    print(f"  DiffusionProcess.q_sample: OK — shape {xt.shape}")


def test_dit():
    from models.dit import DiTInpainting
    model = DiTInpainting(n_mels=80, hidden_size=128, depth=2, num_heads=4)
    xt = torch.randn(2, 80, 50)
    masked = torch.randn(2, 80, 50)
    t = torch.randint(0, 1000, (2,))
    out = model(xt, masked, t)
    assert out.shape == xt.shape, f"DiT output shape mismatch: {out.shape}"
    print(f"  DiTInpainting: OK — output shape {out.shape}")


def test_unet():
    from models.unet import UNetInpainting
    model = UNetInpainting(n_mels=80, base_channels=32, channel_mult=(1, 2), use_wavlm=False)
    xt = torch.randn(2, 80, 64)
    masked = torch.randn(2, 80, 64)
    t = torch.randint(0, 1000, (2,))
    out = model(xt, masked, t)
    assert out.shape == xt.shape, f"UNet output shape mismatch: {out.shape}"
    print(f"  UNetInpainting: OK — output shape {out.shape}")


def test_guidance():
    from modules.guidance import ClassifierFreeGuidance, GradientNormalizer
    eps_c = torch.randn(2, 80, 50)
    eps_u = torch.randn(2, 80, 50)
    out = ClassifierFreeGuidance.apply(eps_c, eps_u, w1=1.0)
    assert out.shape == eps_c.shape
    print(f"  ClassifierFreeGuidance: OK")

    grad = torch.randn_like(eps_c)
    normalized = GradientNormalizer.normalize(eps_c, grad, w2=1.0)
    assert normalized.shape == eps_c.shape
    print(f"  GradientNormalizer: OK")


def main():
    print("Running PGDI smoke tests...\n")
    tests = [
        ("Mel Spectrogram Processor", test_mel_processor),
        ("Masking Strategies", test_masking),
        ("Diffusion Process", test_diffusion),
        ("DiT Model", test_dit),
        ("U-Net Model", test_unet),
        ("Guidance Modules", test_guidance),
    ]

    passed, failed = 0, 0
    for name, fn in tests:
        print(f"[{name}]")
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*40}")
    print(f"Results: {passed}/{len(tests)} passed, {failed} failed")

    if failed == 0:
        print("All tests passed! Ready to train.")
        print("\nNext: python scripts/generate_samples.py")


if __name__ == "__main__":
    main()
