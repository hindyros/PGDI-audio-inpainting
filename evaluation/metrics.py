"""
Evaluation metrics from the PGDI paper:
- WER (Word Error Rate) — via jiwer
- SpeechBLEU — bilingual evaluation understudy for speech
- Distance MOS — perceptual quality proxy
- Mel-Cepstral Distortion (MCD)
- LogF0-MSE — pitch tracking accuracy
"""

import torch
import numpy as np
from typing import Optional, List


def mel_cepstral_distortion(mel_hat: np.ndarray, mel_ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """
    Mel-Cepstral Distortion (MCD) on inpainted region.
    mel_hat, mel_ref: (n_mels, L) arrays
    mask: (L,) binary mask, 0 = inpainted region
    """
    if mask is not None:
        inpaint_idx = np.where(mask == 0)[0]
        mel_hat = mel_hat[:, inpaint_idx]
        mel_ref = mel_ref[:, inpaint_idx]

    if mel_hat.shape[1] == 0:
        return 0.0

    diff = mel_hat - mel_ref
    mcd = (10.0 / np.log(10.0)) * np.sqrt(2.0 * (diff ** 2).sum(axis=0)).mean()
    return float(mcd)


def logf0_mse(wav_hat: np.ndarray, wav_ref: np.ndarray, sample_rate: int = 16000) -> float:
    """
    Log F0 MSE on inpainted segment using CREPE or pyin pitch tracker.
    Evaluates pitch accuracy.
    """
    try:
        import librosa
        f0_hat = librosa.yin(wav_hat, fmin=50, fmax=500, sr=sample_rate)
        f0_ref = librosa.yin(wav_ref, fmin=50, fmax=500, sr=sample_rate)
        # Voiced frames only
        voiced = (f0_hat > 60) & (f0_ref > 60)
        if voiced.sum() == 0:
            return 0.0
        log_f0_mse = np.mean((np.log(f0_hat[voiced] + 1e-8) - np.log(f0_ref[voiced] + 1e-8)) ** 2)
        return float(log_f0_mse)
    except Exception as e:
        print(f"LogF0 MSE failed: {e}")
        return 0.0


def word_error_rate(hypotheses: List[str], references: List[str]) -> float:
    """WER using jiwer."""
    try:
        import jiwer
        return jiwer.wer(references, hypotheses)
    except ImportError:
        print("jiwer not installed. Run: pip install jiwer")
        return -1.0


def speech_bleu(hypotheses: List[str], references: List[str]) -> float:
    """
    SpeechBLEU: BLEU score on ASR transcripts of inpainted audio.
    Measures content preservation.
    """
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
        smoothie = SmoothingFunction().method4
        refs = [[ref.split()] for ref in references]
        hyps = [hyp.split() for hyp in hypotheses]
        return corpus_bleu(refs, hyps, smoothing_function=smoothie)
    except ImportError:
        print("nltk not installed. Run: pip install nltk")
        return -1.0


def pesq_score(wav_hat: np.ndarray, wav_ref: np.ndarray, sample_rate: int = 16000) -> float:
    """
    PESQ (Perceptual Evaluation of Speech Quality).
    Useful for VoIP quality assessment.
    """
    try:
        from pesq import pesq
        mode = "wb" if sample_rate >= 16000 else "nb"
        return pesq(sample_rate, wav_ref, wav_hat, mode)
    except ImportError:
        print("pesq not installed. Run: pip install pesq")
        return -1.0


def stoi_score(wav_hat: np.ndarray, wav_ref: np.ndarray, sample_rate: int = 16000) -> float:
    """Short-Time Objective Intelligibility (STOI) score."""
    try:
        from pystoi import stoi
        return stoi(wav_ref, wav_hat, sample_rate, extended=False)
    except ImportError:
        print("pystoi not installed. Run: pip install pystoi")
        return -1.0


class PGDIEvaluator:
    """Full evaluation suite matching PGDI paper metrics."""

    def __init__(self, asr_model_name: str = "facebook/wav2vec2-base-960h", sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self._load_asr(asr_model_name)

    def _load_asr(self, model_name: str):
        try:
            from transformers import pipeline
            self.asr_pipeline = pipeline("automatic-speech-recognition", model=model_name)
        except Exception:
            self.asr_pipeline = None

    def transcribe(self, waveform: np.ndarray) -> str:
        if self.asr_pipeline is None:
            return ""
        result = self.asr_pipeline({"raw": waveform, "sampling_rate": self.sample_rate})
        return result["text"].lower().strip()

    def evaluate(
        self,
        wav_hat: np.ndarray,
        wav_ref: np.ndarray,
        mel_hat: np.ndarray,
        mel_ref: np.ndarray,
        mask: Optional[np.ndarray] = None,
        reference_text: Optional[str] = None,
    ) -> dict:
        """Compute all paper metrics."""
        results = {}

        # Acoustic metrics
        results["mcd"] = mel_cepstral_distortion(mel_hat, mel_ref, mask)
        results["logf0_mse"] = logf0_mse(wav_hat, wav_ref, self.sample_rate)
        results["pesq"] = pesq_score(wav_hat, wav_ref, self.sample_rate)
        results["stoi"] = stoi_score(wav_hat, wav_ref, self.sample_rate)

        # Intelligibility metrics (require ASR)
        if self.asr_pipeline is not None:
            hyp = self.transcribe(wav_hat)
            ref = reference_text or self.transcribe(wav_ref)
            results["wer"] = word_error_rate([hyp], [ref])
            results["speech_bleu"] = speech_bleu([hyp], [ref])
            results["asr_transcript"] = hyp
        else:
            results["wer"] = -1.0
            results["speech_bleu"] = -1.0

        return results
