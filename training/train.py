"""
Training script for PGDI audio inpainting model.

Trains on LibriSpeech (train-clean-100 + train-clean-360 ≈ 460h)
or any audio dataset configured via manifest files.

Usage:
    python training/train.py --config configs/dit_config.yaml
    python training/train.py --config configs/unet_config.yaml
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm
import wandb

from modules.mel_spectrogram import MelSpectrogramProcessor
from modules.masking import GapMasker, PacketLossMasker
from modules.diffusion import DiffusionProcess
from data.dataset import AudioInpaintingDataset
from training.losses import DiffusionLoss


def build_model(cfg):
    backbone = cfg.model.backbone
    if backbone == "unet":
        from models.unet import UNetInpainting
        return UNetInpainting(
            n_mels=cfg.mel.n_mels,
            base_channels=cfg.model.base_channels,
            channel_mult=tuple(cfg.model.channel_mult),
            num_res_blocks=cfg.model.num_res_blocks,
            dropout=cfg.model.dropout,
            use_wavlm=cfg.model.use_wavlm,
        )
    elif backbone == "dit":
        from models.dit import DiTInpainting
        return DiTInpainting(
            n_mels=cfg.mel.n_mels,
            hidden_size=cfg.model.hidden_size,
            depth=cfg.model.depth,
            num_heads=cfg.model.num_heads,
            mlp_ratio=cfg.model.mlp_ratio,
            dropout=cfg.model.dropout,
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone}")


def train(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Build components
    mel_processor = MelSpectrogramProcessor(
        sample_rate=cfg.mel.sample_rate,
        n_fft=cfg.mel.n_fft,
        hop_length=cfg.mel.hop_length,
        n_mels=cfg.mel.n_mels,
        fmin=cfg.mel.fmin,
        fmax=cfg.mel.fmax,
    )

    masker = GapMasker(
        sample_rate=cfg.mel.sample_rate,
        hop_length=cfg.mel.hop_length,
        gap_sizes=list(cfg.masking.gap_sizes),
    )

    diffusion = DiffusionProcess(
        num_timesteps=cfg.diffusion.num_timesteps,
        beta_start=cfg.diffusion.beta_start,
        beta_end=cfg.diffusion.beta_end,
    ).to(device)

    model = build_model(cfg).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=cfg.training.warmup_steps,
    )

    # Dataset & DataLoader
    train_dataset = AudioInpaintingDataset(
        manifest_path=cfg.data.train_manifest,
        mel_processor=mel_processor,
        masker=masker,
        max_audio_length=cfg.data.max_audio_length,
        sample_rate=cfg.mel.sample_rate,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    # Logging
    use_wandb = False
    try:
        wandb.init(project="pgdi-audio-inpainting", config=OmegaConf.to_container(cfg))
        use_wandb = True
    except Exception:
        pass

    loss_fn = DiffusionLoss()
    os.makedirs("checkpoints", exist_ok=True)

    step = 0
    model.train()

    while step < cfg.training.max_steps:
        for batch in train_loader:
            mel = batch["mel"].to(device)         # (B, n_mels, L)
            masked_mel = batch["masked_mel"].to(device)
            mask = batch["mask"].to(device)

            B = mel.shape[0]
            t = torch.randint(0, diffusion.T, (B,), device=device)
            noise = torch.randn_like(mel)

            # Forward: add noise to ground truth
            xt = diffusion.q_sample(mel, t, noise)

            # Inpainting constraint: known regions get noisy ground truth
            xt_in = xt * (1 - mask) + diffusion.q_sample(mel, t, noise) * mask

            # Classifier-free guidance: dropout conditioning
            condition = batch.get("wavlm_emb")
            if condition is not None:
                condition = condition.to(device)
                drop_mask = torch.rand(B, device=device) < cfg.diffusion.cond_dropout_prob
                condition[drop_mask] = 0.0

            # Predict noise
            pred_noise = model(xt_in, masked_mel, t, condition=condition)

            loss = loss_fn(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            optimizer.step()

            if step < cfg.training.warmup_steps:
                scheduler.step()

            if step % cfg.training.log_every == 0:
                print(f"Step {step:06d} | Loss: {loss.item():.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
                if use_wandb:
                    wandb.log({"loss": loss.item(), "lr": optimizer.param_groups[0]["lr"]}, step=step)

            if step % cfg.training.save_every == 0 and step > 0:
                ckpt_path = f"checkpoints/{cfg.model.backbone}_step{step:07d}.pt"
                torch.save({
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "cfg": OmegaConf.to_container(cfg),
                }, ckpt_path)
                print(f"Saved checkpoint: {ckpt_path}")

            step += 1
            if step >= cfg.training.max_steps:
                break

    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    train(cfg)
