"""
PyTorch Dataset for audio inpainting training and evaluation.

Loads audio from JSON manifests in the format:
[
  {"audio_path": "...", "duration": 4.2, "text": "hello world"},
  ...
]

Applies mel-spectrogram processing and random gap masking.
"""

import json
import torch
import torchaudio
import random
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, Dict, Any

from modules.mel_spectrogram import MelSpectrogramProcessor
from modules.masking import GapMasker


class AudioInpaintingDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        mel_processor: MelSpectrogramProcessor,
        masker: GapMasker,
        max_audio_length: float = 10.0,
        min_audio_length: float = 1.0,
        sample_rate: int = 16000,
        fixed_gap_seconds: Optional[float] = None,
    ):
        self.mel_processor = mel_processor
        self.masker = masker
        self.max_audio_length = max_audio_length
        self.min_audio_length = min_audio_length
        self.sample_rate = sample_rate
        self.fixed_gap_seconds = fixed_gap_seconds

        with open(manifest_path) as f:
            self.samples = json.load(f)

        # Filter by duration
        self.samples = [
            s for s in self.samples
            if min_audio_length <= s.get("duration", float("inf")) <= max_audio_length
        ]
        print(f"Dataset: {len(self.samples)} samples from {manifest_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        audio_path = sample["audio_path"]
        text = sample.get("text", "")

        # Load audio
        waveform, sr = torchaudio.load(audio_path)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        waveform = waveform.mean(0)  # mono

        # Random crop if too long
        max_samples = int(self.max_audio_length * self.sample_rate)
        if waveform.shape[0] > max_samples:
            start = random.randint(0, waveform.shape[0] - max_samples)
            waveform = waveform[start: start + max_samples]

        # Mel spectrogram
        mel = self.mel_processor(waveform.unsqueeze(0)).squeeze(0)  # (n_mels, L)

        # Apply gap mask
        masked_mel, mask = self.masker(mel, gap_seconds=self.fixed_gap_seconds)

        return {
            "mel": mel,                   # (n_mels, L) ground truth
            "masked_mel": masked_mel,     # (n_mels, L) with gap zeroed
            "mask": mask,                 # (1, L) binary mask
            "text": text,
            "audio_path": audio_path,
        }

    @staticmethod
    def collate_fn(batch):
        """Pad sequences to same length within batch."""
        max_L = max(b["mel"].shape[-1] for b in batch)
        n_mels = batch[0]["mel"].shape[0]

        mels, masked_mels, masks = [], [], []
        for b in batch:
            L = b["mel"].shape[-1]
            pad = max_L - L
            mels.append(torch.nn.functional.pad(b["mel"], (0, pad)))
            masked_mels.append(torch.nn.functional.pad(b["masked_mel"], (0, pad)))
            masks.append(torch.nn.functional.pad(b["mask"], (0, pad), value=1.0))

        return {
            "mel": torch.stack(mels),
            "masked_mel": torch.stack(masked_mels),
            "mask": torch.stack(masks),
            "text": [b["text"] for b in batch],
            "audio_path": [b["audio_path"] for b in batch],
        }


class PacketLossDataset(AudioInpaintingDataset):
    """
    Dataset variant that simulates realistic network packet loss
    rather than clean contiguous gaps — for VoIP/WebRTC training.
    """

    def __init__(self, *args, packet_loss_masker=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.packet_loss_masker = packet_loss_masker

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = super().__getitem__(idx)
        if self.packet_loss_masker is not None:
            masked_mel, mask = self.packet_loss_masker(item["mel"])
            item["masked_mel"] = masked_mel
            item["mask"] = mask
        return item
