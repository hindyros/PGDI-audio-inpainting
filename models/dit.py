"""
Diffusion Transformer (DiT) backbone for PGDI.
Best-performing architecture in the paper.

Key design (per PGDI paper):
- Input: concatenation of [noisy mel, masked mel] along channel dim → no external speaker embed needed
- Zero-initialized adaptive LayerNorm (adaLN-Zero) conditioned on timestep
- Patch-based processing of mel spectrogram
- Standard transformer blocks with pre-norm

Reference: Peebles & Xie "Scalable Diffusion Models with Transformers" (DiT)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply adaptive layer norm modulation."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embeddings → MLP."""

    def __init__(self, hidden_size: int, freq_embed_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_embed_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.freq_embed_size = freq_embed_size

    @staticmethod
    def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device).float() / half
        )
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.sinusoidal(t, self.freq_embed_size)
        return self.mlp(t_freq)


class DiTBlock(nn.Module):
    """
    Transformer block with adaLN-Zero conditioning.
    Conditions on timestep embedding via zero-initialized scale/shift/gate.
    """

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_size),
        )
        # adaLN-Zero: 6 parameters (shift1, scale1, gate1, shift2, scale2, gate2)
        # Zero-initialized so identity at start of training
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, D) token sequence
        c: (B, D) conditioning (timestep embedding)
        """
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN_modulation(c).chunk(6, dim=-1)

        # Self-attention with adaLN
        h = modulate(self.norm1(x), shift1, scale1)
        attn_out, _ = self.attn(h, h, h)
        x = x + gate1.unsqueeze(1) * attn_out

        # MLP with adaLN
        h = modulate(self.norm2(x), shift2, scale2)
        x = x + gate2.unsqueeze(1) * self.mlp(h)

        return x


class DiTFinalLayer(nn.Module):
    """Zero-initialized output projection."""

    def __init__(self, hidden_size: int, patch_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )
        self.linear = nn.Linear(hidden_size, patch_dim)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm(x), shift, scale)
        return self.linear(x)


class DiTInpainting(nn.Module):
    """
    DiT-based mel spectrogram inpainting model.

    Input: [noisy_mel; masked_mel] concatenated along frequency axis → (2*n_mels, L)
    No external speaker embeddings needed — context is implicit in masked_mel.

    Patchification: divide (2*n_mels, L) into patches of size (patch_f, patch_t)
    """

    def __init__(
        self,
        n_mels: int = 80,
        hidden_size: int = 512,
        depth: int = 12,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        patch_t: int = 4,    # time patch size
        patch_f: int = 1,    # freq patch size (usually 1 for mel)
    ):
        super().__init__()
        self.n_mels = n_mels
        self.patch_t = patch_t
        self.patch_f = patch_f

        # Input: 2 channels (noisy + masked), each (n_mels, L)
        self.in_channels = 2
        patch_dim = self.in_channels * patch_f * patch_t  # tokens per patch
        self.patch_embed = nn.Linear(patch_dim, hidden_size)

        # Output: predict noise for 1 channel (n_mels, L)
        out_patch_dim = 1 * patch_f * patch_t
        self.final_layer = DiTFinalLayer(hidden_size, out_patch_dim)

        # Positional embedding (learned)
        self.pos_embed = None  # initialized lazily based on sequence length

        # Timestep embedding
        self.t_embedder = TimestepEmbedder(hidden_size)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        self.hidden_size = hidden_size
        self._init_weights()

    def _init_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.apply(_basic_init)

    def _patchify(self, x: torch.Tensor) -> tuple:
        """
        x: (B, C, F, T) where C=2, F=n_mels, T=L
        Returns: (B, N, patch_dim), (n_patches_f, n_patches_t)
        """
        B, C, Fq, T = x.shape
        pf, pt = self.patch_f, self.patch_t

        # Pad T to be divisible by pt
        pad_t = (pt - T % pt) % pt
        if pad_t > 0:
            x = F.pad(x, (0, pad_t))
        T_pad = x.shape[-1]

        nf = Fq // pf
        nt = T_pad // pt

        # (B, C, nf, pf, nt, pt) → (B, nf*nt, C*pf*pt)
        x = x.view(B, C, nf, pf, nt, pt)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(B, nf * nt, C * pf * pt)
        return x, (nf, nt, T_pad)

    def _unpatchify(self, x: torch.Tensor, nf: int, nt: int, T_pad: int, T_orig: int) -> torch.Tensor:
        """
        x: (B, N, out_patch_dim) where out_patch_dim = pf*pt
        Returns: (B, n_mels, T_orig)
        """
        B = x.shape[0]
        pf, pt = self.patch_f, self.patch_t
        x = x.view(B, nf, nt, pf, pt)
        x = x.permute(0, 1, 3, 2, 4).contiguous()  # (B, nf, pf, nt, pt)
        x = x.view(B, nf * pf, nt * pt)           # (B, F, T_pad)
        return x[:, :, :T_orig]                     # trim padding

    def _get_pos_embed(self, n_tokens: int, device: torch.device) -> torch.Tensor:
        if self.pos_embed is None or self.pos_embed.shape[1] != n_tokens:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, n_tokens, self.hidden_size, device=device)
            )
            nn.init.normal_(self.pos_embed, std=0.02)
        return self.pos_embed.to(device)

    def forward(
        self,
        xt: torch.Tensor,           # (B, n_mels, L) noisy mel
        masked_mel: torch.Tensor,   # (B, n_mels, L) masked context
        t: torch.Tensor,            # (B,) timestep integers
        condition: Optional[torch.Tensor] = None,  # unused (context via masked_mel)
    ) -> torch.Tensor:
        B, F, L = xt.shape

        # Concatenate along channel: (B, 2, n_mels, L)
        x = torch.stack([xt, masked_mel], dim=1)

        # Patchify
        tokens, (nf, nt, T_pad) = self._patchify(x)  # (B, N, patch_dim)
        tokens = self.patch_embed(tokens)              # (B, N, hidden)
        tokens = tokens + self._get_pos_embed(tokens.shape[1], tokens.device)

        # Timestep conditioning
        c = self.t_embedder(t)  # (B, hidden)

        # Transformer blocks
        for block in self.blocks:
            tokens = block(tokens, c)

        # Output projection
        out = self.final_layer(tokens, c)              # (B, N, pf*pt)
        out = self._unpatchify(out, nf, nt, T_pad, L)  # (B, n_mels, L)
        return out
