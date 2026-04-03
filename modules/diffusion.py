"""
DDPM diffusion process for audio inpainting (PGDI paper).

Key properties:
- Loss: MSE between predicted and true noise
- Inpainting constraint: known regions are replaced with noisy ground truth at each step
- Classifier-free guidance weight w1
- ASR/Phoneme guidance weight w2 (applied for t <= asr_start_t)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Callable


def linear_beta_schedule(num_timesteps: int, beta_start=0.0001, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, num_timesteps)


class DiffusionProcess:
    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
    ):
        self.T = num_timesteps

        betas = linear_beta_schedule(num_timesteps, beta_start, beta_end)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )

        # Store all as plain tensors (not nn.Module)
        self._buffers = {
            "betas": betas,
            "alphas": alphas,
            "alphas_cumprod": alphas_cumprod,
            "alphas_cumprod_prev": alphas_cumprod_prev,
            "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod),
            "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod),
            "sqrt_recip_alphas": torch.sqrt(1.0 / alphas),
            "posterior_variance": betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        }

    def register_buffer(self, name, tensor):
        setattr(self, name, tensor)

    def to(self, device):
        for k, v in self._buffers.items():
            setattr(self, k, v.to(device))
        return self

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward process: q(x_t | x_0)."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sqrt_alpha * x0 + sqrt_one_minus * noise

    def training_loss(
        self,
        model: nn.Module,
        x0: torch.Tensor,
        masked_mel: torch.Tensor,
        mask: torch.Tensor,
        t: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
        cond_dropout_prob: float = 0.2,
    ) -> torch.Tensor:
        """
        Compute MSE noise prediction loss (Eq. 1 in paper).
        Applies classifier-free guidance via conditioning dropout.
        """
        B = x0.shape[0]
        device = x0.device

        if t is None:
            t = torch.randint(0, self.T, (B,), device=device)

        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)

        # Apply inpainting constraint: known regions use noisy ground truth
        xt_inpaint = xt * (1 - mask) + self.q_sample(x0, t, noise) * mask

        # Classifier-free guidance: randomly drop conditioning
        if condition is not None and cond_dropout_prob > 0:
            drop = torch.rand(B, device=device) < cond_dropout_prob
            condition_input = condition.clone()
            condition_input[drop] = 0.0
        else:
            condition_input = condition

        predicted_noise = model(xt_inpaint, masked_mel, t, condition=condition_input)
        loss = F.mse_loss(predicted_noise, noise)
        return loss

    @torch.no_grad()
    def p_sample_inpaint(
        self,
        model: nn.Module,
        x0_known: torch.Tensor,
        mask: torch.Tensor,
        shape: tuple,
        device: torch.device,
        condition: Optional[torch.Tensor] = None,
        w1: float = 1.0,
        w2: float = 1.0,
        asr_start_t: int = 200,
        phoneme_guidance_fn: Optional[Callable] = None,
    ) -> torch.Tensor:
        """
        Reverse diffusion with dual guidance (Algorithm 1 from paper):
        1. Classifier-free guidance (w1)
        2. Phoneme/ASR guidance (w2) for t <= asr_start_t

        Inpainting constraint applied at each step: known regions renoised.
        """
        xt = torch.randn(shape, device=device)

        for t_val in reversed(range(self.T)):
            t = torch.full((shape[0],), t_val, device=device, dtype=torch.long)
            xt = self._p_sample_step(
                model, xt, x0_known, mask, t, t_val,
                condition, w1, w2, asr_start_t, phoneme_guidance_fn
            )

        return xt

    def _p_sample_step(
        self,
        model,
        xt,
        x0_known,
        mask,
        t,
        t_val,
        condition,
        w1,
        w2,
        asr_start_t,
        phoneme_guidance_fn,
    ):
        B = xt.shape[0]
        device = xt.device

        # Inpainting constraint: replace known region with noisy x0
        noise = torch.randn_like(xt)
        xt_known = self.q_sample(x0_known, t, noise)
        xt_in = xt * (1 - mask) + xt_known * mask

        # Classifier-free guidance (Eq. 2 in paper)
        masked_mel = x0_known * mask  # context conditioning
        eps_cond = model(xt_in, masked_mel, t, condition=condition)
        eps_uncond = model(xt_in, masked_mel, t, condition=None)
        eps = (1 + w1) * eps_cond - w1 * eps_uncond

        # Phoneme/ASR guidance (Eq. 3 in paper) — only final steps
        if phoneme_guidance_fn is not None and t_val <= asr_start_t:
            with torch.enable_grad():
                xt_in_g = xt_in.detach().requires_grad_(True)
                asr_loss = phoneme_guidance_fn(xt_in_g, t)
                grad = torch.autograd.grad(asr_loss.sum(), xt_in_g)[0]
                # Gradient normalization
                grad_norm = grad.norm() + 1e-8
                eps_norm = eps.norm() + 1e-8
                eps = eps + w2 * (eps_norm / grad_norm) * grad

        # Compute x_{t-1}
        beta_t = self.betas[t_val]
        alpha_t = self.alphas[t_val]
        alpha_cumprod_t = self.alphas_cumprod[t_val]
        sqrt_recip_alpha = self.sqrt_recip_alphas[t_val]

        coef = beta_t / torch.sqrt(1.0 - alpha_cumprod_t)
        mean = sqrt_recip_alpha * (xt - coef * eps)

        if t_val > 0:
            posterior_var = self.posterior_variance[t_val]
            z = torch.randn_like(xt)
            xt_prev = mean + torch.sqrt(posterior_var) * z
        else:
            xt_prev = mean

        return xt_prev
