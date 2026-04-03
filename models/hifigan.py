"""
HiFi-GAN vocoder wrapper for mel → waveform conversion.
The paper trains HiFi-GAN on the same mel-spectrogram configuration:
- n_fft=640, hop=160, n_mels=80, sr=16000

Supports:
1. Loading pretrained HiFi-GAN checkpoint
2. Loading from huggingface SpeechT5 HiFi-GAN (readily available)
3. Placeholder for training your own
"""

import torch
import torch.nn as nn
from typing import Optional


class HiFiGANVocoder(nn.Module):
    """Wrapper around HiFi-GAN for mel → waveform."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        use_pretrained_hf: bool = True,
        device: torch.device = None,
    ):
        super().__init__()
        self.device = device or torch.device("cpu")
        self.vocoder = None

        if checkpoint_path:
            self._load_from_checkpoint(checkpoint_path)
        elif use_pretrained_hf:
            self._load_from_huggingface()

    def _load_from_huggingface(self):
        """Load Microsoft SpeechT5 HiFi-GAN (16kHz, 80 mel bins — matches paper config)."""
        try:
            from transformers import SpeechT5HifiGan
            self.vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
            self.vocoder = self.vocoder.to(self.device)
            self.vocoder.eval()
            for p in self.vocoder.parameters():
                p.requires_grad_(False)
            print("Loaded SpeechT5 HiFi-GAN from HuggingFace.")
        except Exception as e:
            print(f"Could not load HiFi-GAN from HuggingFace: {e}")
            print("Falling back to Griffin-Lim vocoder.")
            self.vocoder = None

    def _load_from_checkpoint(self, path: str):
        """Load custom HiFi-GAN checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        # Adapt to your checkpoint format
        if "generator" in checkpoint:
            state_dict = checkpoint["generator"]
        else:
            state_dict = checkpoint
        # Build generator and load weights (define architecture separately)
        raise NotImplementedError(
            "Custom HiFi-GAN checkpoint loading requires matching Generator architecture. "
            "See https://github.com/jik876/hifi-gan for reference implementation."
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mel: (B, n_mels, L) or (n_mels, L) normalized log mel spectrogram
        Returns:
            waveform: (B, T) audio samples
        """
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)

        if self.vocoder is not None:
            with torch.no_grad():
                # SpeechT5 HiFi-GAN expects (B, L, n_mels)
                mel_t = mel.permute(0, 2, 1)
                waveform = self.vocoder(mel_t)
        else:
            # Griffin-Lim fallback
            waveform = self._griffin_lim_fallback(mel)

        return waveform

    def _griffin_lim_fallback(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Griffin-Lim algorithm as fallback vocoder.
        Lower quality but requires no pretrained model.
        """
        import torchaudio.transforms as T

        # Denormalize mel (reverse [-1,1] normalization — approximate)
        mel_db = (mel + 1) / 2 * 80.0 - 80.0
        mel_power = 10 ** (mel_db / 10.0)

        griffin_lim = T.GriffinLim(
            n_fft=640,
            hop_length=160,
            n_iter=32,
        ).to(mel.device)

        # Invert mel filterbank (approximate)
        # Use InverseMelScale then GriffinLim
        inv_mel = T.InverseMelScale(
            n_stft=321,
            n_mels=80,
            sample_rate=16000,
            f_min=20.0,
            f_max=8000.0,
        ).to(mel.device)

        spec = inv_mel(mel_power)
        waveform = griffin_lim(spec)
        return waveform
