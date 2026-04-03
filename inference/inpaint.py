"""
Inference pipeline for PGDI audio inpainting.

Reconstructs missing audio segments using reverse diffusion with:
1. Classifier-free guidance (w1)
2. Optional phoneme/ASR guidance (w2) when transcript is available

Usage:
    python inference/inpaint.py \
        --checkpoint checkpoints/dit_step1000000.pt \
        --audio path/to/audio.wav \
        --gap_start 1.5 \
        --gap_duration 0.5 \
        --transcript "hello world" \
        --output output/inpainted.wav
"""

import torch
import torchaudio
import argparse
import os
from pathlib import Path
from omegaconf import OmegaConf

from modules.mel_spectrogram import MelSpectrogramProcessor
from modules.masking import GapMasker
from modules.diffusion import DiffusionProcess
from modules.guidance import ClassifierFreeGuidance, GradientNormalizer, PhonemeGuidance
from models.hifigan import HiFiGANVocoder


def load_model(checkpoint_path: str, device: torch.device):
    """Load model and config from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = OmegaConf.create(ckpt["cfg"])

    backbone = cfg.model.backbone
    if backbone == "unet":
        from models.unet import UNetInpainting
        model = UNetInpainting(
            n_mels=cfg.mel.n_mels,
            base_channels=cfg.model.base_channels,
            channel_mult=tuple(cfg.model.channel_mult),
            num_res_blocks=cfg.model.num_res_blocks,
            dropout=0.0,
        )
    elif backbone == "dit":
        from models.dit import DiTInpainting
        model = DiTInpainting(
            n_mels=cfg.mel.n_mels,
            hidden_size=cfg.model.hidden_size,
            depth=cfg.model.depth,
            num_heads=cfg.model.num_heads,
            mlp_ratio=cfg.model.mlp_ratio,
            dropout=0.0,
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    return model, cfg


@torch.no_grad()
def inpaint_audio(
    audio_path: str,
    model,
    mel_processor: MelSpectrogramProcessor,
    diffusion: DiffusionProcess,
    vocoder: HiFiGANVocoder,
    gap_start_sec: float,
    gap_duration_sec: float,
    device: torch.device,
    transcript: str = None,
    w1: float = 1.0,
    w2: float = 1.0,
    asr_start_t: int = 200,
    cfg=None,
) -> torch.Tensor:
    """
    Inpaint a single audio file.
    Returns reconstructed waveform tensor.
    """
    # Load audio
    waveform, sr = torchaudio.load(audio_path)
    if sr != mel_processor.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, mel_processor.sample_rate)
    waveform = waveform.mean(0)  # mono: (T,)

    # Mel spectrogram
    mel = mel_processor(waveform.unsqueeze(0)).squeeze(0).to(device)  # (n_mels, L)

    # Create gap mask
    masker = GapMasker(
        sample_rate=mel_processor.sample_rate,
        hop_length=mel_processor.hop_length,
    )
    gap_start_frame = masker.seconds_to_frames(gap_start_sec)
    masked_mel, mask = masker(mel, gap_seconds=gap_duration_sec, gap_start_frame=gap_start_frame)

    print(f"Audio: {Path(audio_path).name} | Gap: {gap_start_sec:.2f}s + {gap_duration_sec:.2f}s")
    print(f"Mel shape: {mel.shape} | Masked frames: {int((1 - mask).sum().item())}")

    # Setup phoneme guidance
    phoneme_guidance_fn = None
    if transcript and w2 > 0:
        phoneme_guide = PhonemeGuidance(device=device)
        def phoneme_guidance_fn(xt, t):
            return phoneme_guide.ctc_loss(xt.unsqueeze(0), transcript)

    # Reverse diffusion with inpainting constraint + guidance
    shape = (1, mel.shape[0], mel.shape[1])
    x0_known = mel.unsqueeze(0)     # (1, n_mels, L)
    mask_batch = mask.unsqueeze(0)  # (1, 1, L)

    # Run sampling with progress
    print("Running reverse diffusion...")
    mel_inpainted = _sample_with_guidance(
        model=model,
        diffusion=diffusion,
        x0_known=x0_known,
        mask=mask_batch,
        masked_mel=masked_mel.unsqueeze(0),
        shape=shape,
        device=device,
        w1=w1,
        w2=w2,
        asr_start_t=asr_start_t,
        phoneme_guidance_fn=phoneme_guidance_fn,
    )

    # Decode mel → waveform
    print("Decoding with HiFi-GAN...")
    waveform_out = vocoder(mel_inpainted.squeeze(0))

    return waveform_out


def _sample_with_guidance(
    model, diffusion, x0_known, mask, masked_mel, shape, device,
    w1, w2, asr_start_t, phoneme_guidance_fn,
):
    """PGDI dual-guidance reverse diffusion sampling."""
    from tqdm import tqdm

    xt = torch.randn(shape, device=device)

    for t_val in tqdm(reversed(range(diffusion.T)), desc="Sampling", total=diffusion.T):
        t = torch.full((shape[0],), t_val, device=device, dtype=torch.long)

        with torch.no_grad():
            # Inpainting constraint
            noise = torch.randn_like(xt)
            xt_known = diffusion.q_sample(x0_known, t, noise)
            xt_in = xt * (1 - mask) + xt_known * mask

            # CFG noise estimates
            eps_cond = model(xt_in, masked_mel, t, condition=None)
            eps_uncond = model(xt_in, masked_mel, t, condition=None)

            # Classifier-free guidance
            eps = ClassifierFreeGuidance.apply(eps_cond, eps_uncond, w1)

        # Phoneme guidance (final steps only)
        if phoneme_guidance_fn is not None and t_val <= asr_start_t and w2 > 0:
            with torch.enable_grad():
                xt_g = xt_in.detach().requires_grad_(True)
                asr_loss = phoneme_guidance_fn(xt_g, t)
                grad = torch.autograd.grad(asr_loss, xt_g)[0]
            eps = GradientNormalizer.normalize(eps, grad, w2)

        # DDPM step
        beta_t = diffusion.betas[t_val]
        sqrt_recip_alpha = diffusion.sqrt_recip_alphas[t_val]
        alpha_cumprod_t = diffusion.alphas_cumprod[t_val]
        coef = beta_t / torch.sqrt(1.0 - alpha_cumprod_t)
        mean = sqrt_recip_alpha * (xt - coef * eps)

        if t_val > 0:
            z = torch.randn_like(xt)
            xt = mean + torch.sqrt(diffusion.posterior_variance[t_val]) * z
        else:
            xt = mean

    return xt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--audio", type=str, required=True)
    parser.add_argument("--gap_start", type=float, default=1.0, help="Gap start in seconds")
    parser.add_argument("--gap_duration", type=float, default=0.5, help="Gap duration in seconds")
    parser.add_argument("--transcript", type=str, default=None, help="Optional: known transcript for phoneme guidance")
    parser.add_argument("--output", type=str, default="output/inpainted.wav")
    parser.add_argument("--w1", type=float, default=1.0, help="CFG guidance weight")
    parser.add_argument("--w2", type=float, default=1.0, help="Phoneme guidance weight (0 to disable)")
    parser.add_argument("--asr_start_t", type=int, default=200, help="Timestep to start phoneme guidance")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, cfg = load_model(args.checkpoint, device)

    mel_processor = MelSpectrogramProcessor(
        sample_rate=cfg.mel.sample_rate,
        n_fft=cfg.mel.n_fft,
        hop_length=cfg.mel.hop_length,
        n_mels=cfg.mel.n_mels,
    )
    diffusion = DiffusionProcess().to(device)
    vocoder = HiFiGANVocoder(device=device)

    waveform_out = inpaint_audio(
        audio_path=args.audio,
        model=model,
        mel_processor=mel_processor,
        diffusion=diffusion,
        vocoder=vocoder,
        gap_start_sec=args.gap_start,
        gap_duration_sec=args.gap_duration,
        device=device,
        transcript=args.transcript,
        w1=args.w1,
        w2=args.w2,
        asr_start_t=args.asr_start_t,
    )

    os.makedirs(Path(args.output).parent, exist_ok=True)
    torchaudio.save(args.output, waveform_out.unsqueeze(0).cpu(), cfg.mel.sample_rate)
    print(f"Saved: {args.output}")
