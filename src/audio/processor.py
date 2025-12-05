"""Audio processor module for TranscriptoSense."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from loguru import logger

from src.core.config import AudioConfig, ModelsConfig


@dataclass
class ProcessedAudio:
    """Container for processed audio data."""

    waveform: np.ndarray
    sample_rate: int
    duration: float
    vad_segments: list[tuple[float, float]] = field(default_factory=list)
    speaker_segments: list[dict[str, Any]] = field(default_factory=list)
    is_denoised: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class AudioProcessor:
    """Main audio processor for VAD, diarization, and preprocessing."""

    def __init__(
        self,
        config: AudioConfig,
        models_config: ModelsConfig,
    ):
        """
        Initialize audio processor.

        Args:
            config: Audio processing configuration
            models_config: Model configuration
        """
        self.config = config
        self.models_config = models_config

        self._vad: Optional[Any] = None
        self._diarizer: Optional[Any] = None
        self._denoiser: Optional[Any] = None

        logger.info("AudioProcessor initialized")

    @property
    def vad(self) -> Any:
        """Get or initialize VAD model."""
        if self._vad is None and self.config.vad_enabled:
            from src.audio.vad import VoiceActivityDetector

            self._vad = VoiceActivityDetector(
                model_name=self.config.vad_model,
                device=self.models_config.device,
            )
        return self._vad

    @property
    def diarizer(self) -> Any:
        """Get or initialize speaker diarizer."""
        if self._diarizer is None and self.config.diarization_enabled:
            from src.audio.diarization import SpeakerDiarizer

            self._diarizer = SpeakerDiarizer(
                model_name=self.config.diarization_model,
                device=self.models_config.device,
            )
        return self._diarizer

    def process(self, audio_path: str | Path) -> ProcessedAudio:
        """
        Process audio file through the full pipeline.

        Args:
            audio_path: Path to audio file

        Returns:
            ProcessedAudio with all processing results
        """
        audio_path = Path(audio_path)
        logger.info(f"Processing audio: {audio_path.name}")

        # Load audio
        waveform, sample_rate = self._load_audio(audio_path)
        duration = len(waveform) / sample_rate

        result = ProcessedAudio(
            waveform=waveform,
            sample_rate=sample_rate,
            duration=duration,
            metadata={"source_file": str(audio_path)},
        )

        # Noise reduction
        if self.config.noise_reduction:
            result.waveform = self._denoise(result.waveform, result.sample_rate)
            result.is_denoised = True

        # Voice Activity Detection
        if self.config.vad_enabled and self.vad:
            result.vad_segments = self.vad.detect(result.waveform, result.sample_rate)
            logger.info(f"VAD detected {len(result.vad_segments)} speech segments")

        # Speaker Diarization
        if self.config.diarization_enabled and self.diarizer:
            result.speaker_segments = self.diarizer.diarize(
                audio_path=audio_path,
                vad_segments=result.vad_segments,
            )
            logger.info(f"Diarization found {len(set(s['speaker'] for s in result.speaker_segments))} speakers")

        return result

    def _load_audio(
        self,
        audio_path: Path,
        target_sr: int = 16000,
    ) -> tuple[np.ndarray, int]:
        """Load and resample audio file."""
        try:
            import librosa

            waveform, sr = librosa.load(audio_path, sr=target_sr, mono=True)
            return waveform, sr
        except ImportError:
            import soundfile as sf

            waveform, sr = sf.read(audio_path)
            if len(waveform.shape) > 1:
                waveform = waveform.mean(axis=1)
            if sr != target_sr:
                # Simple resampling
                import scipy.signal

                waveform = scipy.signal.resample(
                    waveform, int(len(waveform) * target_sr / sr)
                )
            return waveform.astype(np.float32), target_sr

    def _denoise(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Apply noise reduction to audio using spectral gating.

        Args:
            waveform: Audio waveform as numpy array
            sample_rate: Sample rate of the audio

        Returns:
            Denoised waveform
        """
        try:
            import noisereduce as nr

            # Apply stationary noise reduction
            reduced_noise = nr.reduce_noise(
                y=waveform,
                sr=sample_rate,
                stationary=True,
                prop_decrease=0.75,
                n_fft=2048,
                hop_length=512,
            )
            logger.debug("Noise reduction applied successfully")
            return reduced_noise.astype(np.float32)
        except ImportError:
            logger.warning("noisereduce not installed, skipping noise reduction")
            return waveform
        except Exception as e:
            logger.warning(f"Noise reduction failed: {e}")
            return waveform

    def get_audio_info(self, audio_path: str | Path) -> dict[str, Any]:
        """Get basic info about an audio file without full processing."""
        audio_path = Path(audio_path)
        try:
            import librosa

            duration = librosa.get_duration(path=audio_path)
            y, sr = librosa.load(audio_path, sr=None, duration=1)
            return {
                "filename": audio_path.name,
                "duration": duration,
                "sample_rate": sr,
                "channels": 1 if len(y.shape) == 1 else y.shape[0],
            }
        except Exception as e:
            logger.error(f"Failed to get audio info: {e}")
            return {"filename": audio_path.name, "error": str(e)}
