"""
Masking strategies for audio inpainting.

Simulates network connectivity loss patterns:
- Contiguous gap masking (packet burst loss)
- Random packet loss at RTP 20ms packet boundaries
- Variable gap sizes: 0.1s, 0.2s, 0.25s, 0.3s, 0.5s, 1.0s

Binary mask: 1 = known (keep), 0 = missing (inpaint)
Masks are applied uniformly across all frequency bins per time frame.
"""

import torch
import numpy as np
import random
from typing import Tuple, List, Optional


class GapMasker:
    """Contiguous gap mask — simulates a single connectivity dropout."""

    def __init__(
        self,
        sample_rate: int = 16000,
        hop_length: int = 160,
        gap_sizes: List[float] = [0.1, 0.2, 0.25, 0.3, 0.5, 1.0],
    ):
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.gap_sizes = gap_sizes

    def seconds_to_frames(self, seconds: float) -> int:
        return int(seconds * self.sample_rate / self.hop_length)

    def __call__(
        self,
        mel: torch.Tensor,
        gap_seconds: Optional[float] = None,
        gap_start_frame: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            mel: (n_mels, L) mel spectrogram
            gap_seconds: duration of gap; if None, randomly sampled
            gap_start_frame: start frame; if None, randomly placed
        Returns:
            masked_mel: mel with gap zeroed out
            mask: (1, L) binary mask, 1=known, 0=missing
        """
        n_mels, L = mel.shape

        if gap_seconds is None:
            gap_seconds = random.choice(self.gap_sizes)

        gap_frames = self.seconds_to_frames(gap_seconds)
        gap_frames = min(gap_frames, L - 2)  # leave at least 1 frame each side

        if gap_start_frame is None:
            max_start = max(1, L - gap_frames - 1)
            gap_start_frame = random.randint(1, max_start)

        gap_end_frame = min(gap_start_frame + gap_frames, L)

        # Binary mask: 1 = known, 0 = masked
        mask = torch.ones(1, L, dtype=mel.dtype, device=mel.device)
        mask[0, gap_start_frame:gap_end_frame] = 0.0

        masked_mel = mel * mask  # zero-out missing region

        return masked_mel, mask


class PacketLossMasker:
    """
    Simulates realistic RTP packet loss patterns for VoIP/WebRTC.
    Each packet = 20ms at 16kHz = 320 samples.
    Models both random and bursty loss patterns.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        hop_length: int = 160,
        packet_duration_ms: float = 20.0,
        loss_rate: float = 0.05,
        burst_mode: bool = True,
        burst_loss_rate: float = 0.3,   # P(loss | prev lost)
        burst_recovery_rate: float = 0.5,  # P(recover | prev lost)
    ):
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.packet_samples = int(packet_duration_ms * sample_rate / 1000)
        self.packet_frames = max(1, self.packet_samples // hop_length)
        self.loss_rate = loss_rate
        self.burst_mode = burst_mode
        self.burst_loss_rate = burst_loss_rate
        self.burst_recovery_rate = burst_recovery_rate

    def __call__(self, mel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            mel: (n_mels, L)
        Returns:
            masked_mel: mel with lost packets zeroed out
            mask: (1, L) binary mask
        """
        n_mels, L = mel.shape
        n_packets = (L + self.packet_frames - 1) // self.packet_frames

        # Gilbert-Elliott model for bursty packet loss
        if self.burst_mode:
            lost = self._gilbert_elliott_loss(n_packets)
        else:
            lost = np.random.rand(n_packets) < self.loss_rate

        mask = torch.ones(1, L, dtype=mel.dtype, device=mel.device)
        for i, is_lost in enumerate(lost):
            if is_lost:
                start = i * self.packet_frames
                end = min(start + self.packet_frames, L)
                mask[0, start:end] = 0.0

        masked_mel = mel * mask
        return masked_mel, mask

    def _gilbert_elliott_loss(self, n_packets: int) -> np.ndarray:
        """Two-state Markov model for bursty loss (Gilbert-Elliott)."""
        states = np.zeros(n_packets, dtype=bool)
        in_burst = False
        for i in range(n_packets):
            if in_burst:
                if np.random.rand() < self.burst_recovery_rate:
                    in_burst = False
                else:
                    states[i] = True
            else:
                if np.random.rand() < self.loss_rate:
                    states[i] = True
                    if np.random.rand() < self.burst_loss_rate:
                        in_burst = True
        return states


def apply_mask_to_batch(
    mels: torch.Tensor,
    masker: GapMasker,
    gap_seconds: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply masking to a batch of mel spectrograms.
    Args:
        mels: (B, n_mels, L)
    Returns:
        masked_mels: (B, n_mels, L)
        masks: (B, 1, L)
    """
    B = mels.shape[0]
    masked_list, mask_list = [], []
    for i in range(B):
        masked, mask = masker(mels[i], gap_seconds=gap_seconds)
        masked_list.append(masked)
        mask_list.append(mask)
    return torch.stack(masked_list), torch.stack(mask_list)
