"""
Loss functions for PGDI training.
Primary: MSE between predicted noise and true noise (DDPM objective).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionLoss(nn.Module):
    """
    DDPM noise prediction loss (Equation 1 in PGDI paper):
    L = E_{t, x0, eps} [ || eps - eps_theta(x_t, x_masked, t) ||^2 ]
    """

    def forward(
        self,
        pred_noise: torch.Tensor,
        target_noise: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            pred_noise: (B, n_mels, L) predicted noise
            target_noise: (B, n_mels, L) true noise
            mask: (B, 1, L) optional — compute loss only on masked region
        """
        if mask is not None:
            # Loss only on inpainted (missing) region
            inpaint_mask = 1.0 - mask  # 1 = missing
            loss = F.mse_loss(pred_noise * inpaint_mask, target_noise * inpaint_mask)
        else:
            loss = F.mse_loss(pred_noise, target_noise)
        return loss


class MelReconstructionLoss(nn.Module):
    """
    Optional auxiliary loss on reconstructed mel (for evaluation / fine-tuning).
    Not used in PGDI primary training but useful for debugging.
    """

    def forward(self, mel_hat: torch.Tensor, mel_gt: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if mask is not None:
            inpaint_mask = 1.0 - mask
            return F.l1_loss(mel_hat * inpaint_mask, mel_gt * inpaint_mask)
        return F.l1_loss(mel_hat, mel_gt)
