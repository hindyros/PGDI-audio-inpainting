"""
Phoneme-Guided Diffusion Inference (PGDI paper).

Two guidance strategies:
1. Classifier-Free Guidance (CFG) — weight w1
   eps = (1+w1)*eps_cond - w1*eps_uncond

2. ASR/Phoneme Classifier Guidance — weight w2
   - Uses CTC loss against target transcript
   - Applied only for t <= asr_start_t (final diffusion steps)
   - Gradient normalization balances guidance magnitudes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class PhonemeGuidance(nn.Module):
    """
    ASR-based phoneme guidance using CTC loss.
    Uses a pretrained ASR model to guide generation toward a target transcript.
    """

    def __init__(
        self,
        asr_model_name: str = "facebook/wav2vec2-base-960h",
        device: torch.device = None,
    ):
        super().__init__()
        self.device = device or torch.device("cpu")
        self._load_asr_model(asr_model_name)

    def _load_asr_model(self, model_name: str):
        try:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
            self.processor = Wav2Vec2Processor.from_pretrained(model_name)
            self.asr_model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device)
            self.asr_model.eval()
            # Freeze ASR model — only used as loss oracle
            for p in self.asr_model.parameters():
                p.requires_grad_(False)
            self.vocab_size = self.asr_model.config.vocab_size
        except ImportError:
            print("transformers not installed; phoneme guidance disabled.")
            self.asr_model = None

    def ctc_loss(
        self,
        mel_hat: torch.Tensor,
        target_text: str,
        vocoder_fn=None,
    ) -> torch.Tensor:
        """
        Compute CTC loss between predicted mel and target transcript.
        mel_hat: (B, n_mels, L) — differentiable predicted mel
        """
        if self.asr_model is None:
            return torch.tensor(0.0, requires_grad=True)

        # Convert mel to waveform for ASR (requires differentiable vocoder or approximation)
        # In practice, gradient flows through mel -> vocoder -> ASR
        if vocoder_fn is not None:
            wav = vocoder_fn(mel_hat)
        else:
            # Fallback: approximate waveform from mel magnitude (not ideal but functional)
            wav = mel_hat.mean(dim=1)  # (B, L) crude approximation

        # Tokenize target
        labels = self.processor(
            text=target_text,
            return_tensors="pt",
            padding=True,
        ).input_ids.to(self.device)

        input_values = wav
        logits = self.asr_model(input_values).logits  # (B, T, vocab)

        # CTC loss
        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)  # (T, B, C)
        input_lengths = torch.full((log_probs.shape[1],), log_probs.shape[0], dtype=torch.long)
        target_lengths = torch.full((labels.shape[0],), labels.shape[1], dtype=torch.long)

        loss = F.ctc_loss(
            log_probs, labels.view(-1), input_lengths, target_lengths, blank=0
        )
        return loss


class GradientNormalizer:
    """
    Normalizes guidance gradients so CFG and phoneme guidance
    have comparable magnitudes (Section 3.2 of PGDI paper).
    """

    @staticmethod
    def normalize(
        eps_cfg: torch.Tensor,
        grad_guidance: torch.Tensor,
        w2: float,
    ) -> torch.Tensor:
        """
        Scaled guidance:
        eps_final = eps_cfg + w2 * (||eps_cfg|| / ||grad||) * grad
        """
        eps_norm = eps_cfg.norm() + 1e-8
        grad_norm = grad_guidance.norm() + 1e-8
        scale = eps_norm / grad_norm
        return eps_cfg + w2 * scale * grad_guidance


class ClassifierFreeGuidance:
    """
    Classifier-free guidance for conditional diffusion.
    Combines conditional and unconditional score estimates.
    """

    @staticmethod
    def apply(
        eps_cond: torch.Tensor,
        eps_uncond: torch.Tensor,
        w1: float = 1.0,
    ) -> torch.Tensor:
        """
        eps = (1 + w1) * eps_cond - w1 * eps_uncond
        """
        return (1.0 + w1) * eps_cond - w1 * eps_uncond
