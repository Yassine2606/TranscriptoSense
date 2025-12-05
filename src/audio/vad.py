"""Voice Activity Detection module."""
from __future__ import annotations

from typing import Optional

import numpy as np
from loguru import logger


class VoiceActivityDetector:
    """Voice Activity Detector using Silero VAD or similar."""

    def __init__(
        self,
        model_name: str = "silero",
        device: str = "auto",
        threshold: float = 0.5,
        min_speech_duration: float = 0.25,
        min_silence_duration: float = 0.1,
    ):
        """
        Initialize VAD.

        Args:
            model_name: VAD model to use
            device: Device for inference
            threshold: Speech probability threshold
            min_speech_duration: Minimum speech segment duration
            min_silence_duration: Minimum silence between segments
        """
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.threshold = threshold
        self.min_speech_duration = min_speech_duration
        self.min_silence_duration = min_silence_duration

        self._model: Optional[any] = None
        self._utils: Optional[tuple] = None

        logger.info(f"VAD initialized with model: {model_name}")

    def _resolve_device(self, device: str) -> str:
        """Resolve device string."""
        if device == "auto":
            try:
                import torch

                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def _load_model(self) -> None:
        """Load the VAD model."""
        if self._model is not None:
            return

        try:
            import torch

            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            self._model = model.to(self.device)
            self._utils = utils
            logger.info("Silero VAD model loaded")
        except Exception as e:
            logger.warning(f"Failed to load Silero VAD: {e}")
            self._model = "fallback"

    def detect(
        self,
        waveform: np.ndarray,
        sample_rate: int,
    ) -> list[tuple[float, float]]:
        """
        Detect voice activity in audio.

        Args:
            waveform: Audio waveform as numpy array
            sample_rate: Sample rate of the audio

        Returns:
            List of (start, end) tuples for speech segments
        """
        self._load_model()

        if self._model == "fallback":
            return self._fallback_vad(waveform, sample_rate)

        try:
            import torch

            # Silero VAD expects 16kHz
            if sample_rate != 16000:
                import scipy.signal

                waveform = scipy.signal.resample(
                    waveform, int(len(waveform) * 16000 / sample_rate)
                )
                sample_rate = 16000

            # Get speech timestamps
            get_speech_timestamps = self._utils[0]
            audio_tensor = torch.from_numpy(waveform).float()

            speech_timestamps = get_speech_timestamps(
                audio_tensor,
                self._model,
                threshold=self.threshold,
                min_speech_duration_ms=int(self.min_speech_duration * 1000),
                min_silence_duration_ms=int(self.min_silence_duration * 1000),
                sampling_rate=sample_rate,
            )

            # Convert to seconds
            segments = [
                (ts["start"] / sample_rate, ts["end"] / sample_rate)
                for ts in speech_timestamps
            ]

            return segments

        except Exception as e:
            logger.error(f"VAD detection failed: {e}")
            return self._fallback_vad(waveform, sample_rate)

    def _fallback_vad(
        self,
        waveform: np.ndarray,
        sample_rate: int,
    ) -> list[tuple[float, float]]:
        """Simple energy-based VAD fallback."""
        frame_length = int(0.025 * sample_rate)
        hop_length = int(0.010 * sample_rate)

        # Calculate frame energy
        num_frames = (len(waveform) - frame_length) // hop_length + 1
        energy = np.zeros(num_frames)

        for i in range(num_frames):
            start = i * hop_length
            frame = waveform[start : start + frame_length]
            energy[i] = np.sum(frame**2)

        # Normalize energy
        if energy.max() > 0:
            energy = energy / energy.max()

        # Threshold
        threshold = 0.1
        is_speech = energy > threshold

        # Find segments
        segments = []
        in_speech = False
        start_frame = 0

        for i, speech in enumerate(is_speech):
            if speech and not in_speech:
                start_frame = i
                in_speech = True
            elif not speech and in_speech:
                start_time = start_frame * hop_length / sample_rate
                end_time = i * hop_length / sample_rate
                if end_time - start_time >= self.min_speech_duration:
                    segments.append((start_time, end_time))
                in_speech = False

        # Handle last segment
        if in_speech:
            start_time = start_frame * hop_length / sample_rate
            end_time = len(waveform) / sample_rate
            if end_time - start_time >= self.min_speech_duration:
                segments.append((start_time, end_time))

        return segments
