"""
Mel-spectrogram processing as described in the PGDI paper.
- Window size: 640 samples, hop size: 160 samples
- 80 mel-frequency bins (20 Hz to 8 kHz)
- Log compression + dynamic range normalization to [-1, 1]
"""

import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
import numpy as np


class MelSpectrogramProcessor(nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 640,
        hop_length: int = 160,
        n_mels: int = 80,
        fmin: float = 20.0,
        fmax: float = 8000.0,
        log_mel: bool = True,
        normalize: bool = True,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.log_mel = log_mel
        self.normalize = normalize

        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=fmin,
            f_max=fmax,
            power=2.0,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (B, T) or (T,) raw audio
        Returns:
            mel: (B, n_mels, L) normalized mel spectrogram
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        mel = self.mel_transform(waveform)  # (B, n_mels, L)

        if self.log_mel:
            mel = torch.log(mel.clamp(min=1e-5))

        if self.normalize:
            mel = self._dynamic_range_normalize(mel)

        return mel

    def _dynamic_range_normalize(self, mel: torch.Tensor) -> torch.Tensor:
        """Normalize mel to [-1, 1] per sample."""
        # Per-sample min-max normalization
        B = mel.shape[0]
        mel_flat = mel.reshape(B, -1)
        mel_min = mel_flat.min(dim=1)[0].reshape(B, 1, 1)
        mel_max = mel_flat.max(dim=1)[0].reshape(B, 1, 1)
        mel = 2.0 * (mel - mel_min) / (mel_max - mel_min + 1e-8) - 1.0
        return mel

    def frames_to_samples(self, n_frames: int) -> int:
        return n_frames * self.hop_length

    def seconds_to_frames(self, seconds: float) -> int:
        return int(seconds * self.sample_rate / self.hop_length)

    def seconds_to_samples(self, seconds: float) -> int:
        return int(seconds * self.sample_rate)
