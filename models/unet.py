"""
U-Net backbone for PGDI (following Ho et al. with half channels).
Architecture:
- 3 feature map resolutions: (n_mels x L), (n_mels/2 x L/2), (n_mels/4 x L/4)
- WavLM embeddings for speech conditioning (phonetic + speaker info)
- Timestep embedding via sinusoidal positional encoding + MLP
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal timestep embeddings."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=timesteps.device).float() / half
    )
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class TimestepMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t_emb):
        return self.net(t_emb)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, t_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_proj(t_emb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.shortcut(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).view(B, C, H * W).permute(0, 2, 1)
        h, _ = self.attn(h, h, h)
        h = h.permute(0, 2, 1).view(B, C, H, W)
        return x + h


class UNetInpainting(nn.Module):
    """
    U-Net for mel spectrogram inpainting.

    Input: concatenation of [noisy mel, masked mel] → (2*n_mels, L) treated as 2D
    Conditioning: WavLM speech embeddings + timestep
    """

    def __init__(
        self,
        n_mels: int = 80,
        base_channels: int = 128,
        channel_mult=(1, 2, 4),
        num_res_blocks: int = 2,
        dropout: float = 0.1,
        use_wavlm: bool = True,
        wavlm_embed_dim: int = 768,
        wavlm_model_name: str = "microsoft/wavlm-base-plus",
    ):
        super().__init__()
        self.n_mels = n_mels

        # Timestep embedding
        t_dim = base_channels * 4
        self.t_embed = nn.Sequential(
            nn.Linear(base_channels, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )
        self.t_dim = t_dim

        # WavLM conditioning
        self.use_wavlm = use_wavlm
        if use_wavlm:
            self._load_wavlm(wavlm_model_name, wavlm_embed_dim, t_dim)

        # Input: noisy mel + masked mel = 2 channels (treating mels as spatial height)
        in_ch = 2  # [noisy, masked] stacked along channel dim

        channels = [base_channels * m for m in channel_mult]
        self.in_conv = nn.Conv2d(in_ch, channels[0], 3, padding=1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        ch_in = channels[0]
        for i, ch_out in enumerate(channels):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(ch_in, ch_out, t_dim, dropout))
                ch_in = ch_out
            if i < len(channels) - 1:
                blocks.append(AttentionBlock(ch_out))
            self.down_blocks.append(blocks)
            if i < len(channels) - 1:
                self.downsamples.append(nn.Conv2d(ch_out, ch_out, 3, stride=2, padding=1))

        # Bottleneck
        self.mid_block1 = ResBlock(ch_in, ch_in, t_dim, dropout)
        self.mid_attn = AttentionBlock(ch_in)
        self.mid_block2 = ResBlock(ch_in, ch_in, t_dim, dropout)

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for i, ch_out in enumerate(reversed(channels)):
            if i > 0:
                self.upsamples.append(nn.ConvTranspose2d(ch_in, ch_in, 2, stride=2))
            skip_ch = channels[-(i + 1)]
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(ch_in + skip_ch, ch_out, t_dim, dropout))
                ch_in = ch_out
                skip_ch = 0
            if i < len(channels) - 1:
                blocks.append(AttentionBlock(ch_out))
            self.up_blocks.append(blocks)

        self.out_norm = nn.GroupNorm(8, ch_in)
        self.out_conv = nn.Conv2d(ch_in, 1, 3, padding=1)

    def _load_wavlm(self, model_name, embed_dim, t_dim):
        try:
            from transformers import WavLMModel
            self.wavlm = WavLMModel.from_pretrained(model_name)
            for p in self.wavlm.parameters():
                p.requires_grad_(False)  # frozen feature extractor
            self.wavlm_proj = nn.Linear(embed_dim, t_dim)
        except ImportError:
            print("transformers not installed; WavLM conditioning disabled.")
            self.use_wavlm = False

    def get_wavlm_embedding(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract WavLM embeddings from raw waveform."""
        with torch.no_grad():
            outputs = self.wavlm(waveform)
        h = outputs.last_hidden_state.mean(dim=1)  # (B, 768)
        return self.wavlm_proj(h)

    def forward(
        self,
        xt: torch.Tensor,           # (B, n_mels, L) noisy mel
        masked_mel: torch.Tensor,   # (B, n_mels, L) masked context
        t: torch.Tensor,            # (B,) timestep
        condition: Optional[torch.Tensor] = None,  # (B, 768) WavLM or None for CFG
        waveform: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = xt.shape[0]

        # Timestep embedding
        t_emb = sinusoidal_embedding(t, self.t_dim // 4)
        t_emb = self.t_embed(t_emb)  # rough: embed -> MLP

        # Add WavLM conditioning to timestep embedding
        if self.use_wavlm and condition is not None:
            t_emb = t_emb + condition
        elif self.use_wavlm and waveform is not None:
            speech_emb = self.get_wavlm_embedding(waveform)
            t_emb = t_emb + speech_emb

        # Stack noisy and masked mel as 2 input channels: (B, 2, n_mels, L)
        x = torch.stack([xt, masked_mel], dim=1)
        h = self.in_conv(x)

        # Encoder
        skips = []
        for i, blocks in enumerate(self.down_blocks):
            for block in blocks:
                if isinstance(block, ResBlock):
                    h = block(h, t_emb)
                else:
                    h = block(h)
            skips.append(h)
            if i < len(self.downsamples):
                h = self.downsamples[i](h)

        # Bottleneck
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        # Decoder
        for i, blocks in enumerate(self.up_blocks):
            if i > 0:
                h = self.upsamples[i - 1](h)
            skip = skips[-(i + 1)]
            # Pad if shapes mismatch (due to strided conv)
            if h.shape != skip.shape:
                h = F.interpolate(h, size=skip.shape[2:], mode="bilinear", align_corners=False)
            h = torch.cat([h, skip], dim=1)
            for block in blocks:
                if isinstance(block, ResBlock):
                    h = block(h, t_emb)
                else:
                    h = block(h)

        out = self.out_conv(F.silu(self.out_norm(h)))  # (B, 1, n_mels, L)
        return out.squeeze(1)  # (B, n_mels, L)
