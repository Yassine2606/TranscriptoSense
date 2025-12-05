"""Speaker diarization module."""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Optional

# Load environment variables BEFORE importing huggingface_hub
# This suppresses the symlink warning on Windows
from dotenv import load_dotenv
load_dotenv()

# Set HF warning suppression explicitly if not already set
if not os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING"):
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Suppress torchcodec warning from pyannote.audio (not critical, torchaudio is used as fallback)
warnings.filterwarnings("ignore", message=".*torchcodec.*")

import numpy as np
from loguru import logger


class SpeakerDiarizer:
    """Speaker diarization using pyannote.audio or similar."""

    def __init__(
        self,
        model_name: str = "pyannote/speaker-diarization-3.1",
        device: str = "auto",
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ):
        """
        Initialize speaker diarizer.

        Args:
            model_name: Diarization model to use
            device: Device for inference
            min_speakers: Minimum expected speakers
            max_speakers: Maximum expected speakers
        """
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers

        self._pipeline: Optional[Any] = None

        logger.info(f"SpeakerDiarizer initialized with model: {model_name}")

    def _resolve_device(self, device: str) -> str:
        """Resolve device string."""
        if device == "auto":
            try:
                import torch

                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def _load_pipeline(self) -> None:
        """Load the diarization pipeline."""
        if self._pipeline is not None:
            return

        try:
            import torch
            
            # PyTorch 2.6+ has stricter security for torch.load
            # Patch torch.load globally before importing pyannote Pipeline
            _original_torch_load = torch.load
            def _patched_torch_load(*args, **kwargs):
                kwargs['weights_only'] = False
                return _original_torch_load(*args, **kwargs)
            torch.load = _patched_torch_load
            
            try:
                from pyannote.audio import Pipeline

                # Get HF token from environment
                hf_token = os.getenv("HF_TOKEN")
                if not hf_token:
                    logger.warning(
                        "HF_TOKEN not found in environment. "
                        "Set it in .env file or as environment variable. "
                        "Get your token from: https://huggingface.co/settings/tokens"
                    )
                    self._pipeline = "fallback"
                    return

                self._pipeline = Pipeline.from_pretrained(
                    self.model_name,
                    token=hf_token,
                )
                self._pipeline = self._pipeline.to(torch.device(self.device))
                logger.info("Diarization pipeline loaded successfully")
            finally:
                # Restore original torch.load
                torch.load = _original_torch_load

        except Exception as e:
            error_msg = str(e)
            if "403" in error_msg or "gated" in error_msg.lower() or "restricted" in error_msg.lower():
                logger.warning(
                    "Diarization model requires accepting license on HuggingFace. "
                    "Please visit: https://hf.co/pyannote/speaker-diarization-3.1 "
                    "and https://hf.co/pyannote/segmentation-3.0 to accept the terms."
                )
            else:
                logger.warning(f"Failed to load diarization pipeline: {e}")
            self._pipeline = "fallback"

    def diarize(
        self,
        audio_path: str | Path,
        vad_segments: Optional[list[tuple[float, float]]] = None,
        num_speakers: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """
        Perform speaker diarization on audio.

        Args:
            audio_path: Path to audio file
            vad_segments: Pre-computed VAD segments
            num_speakers: Known number of speakers

        Returns:
            List of speaker segments with timing and speaker ID
        """
        self._load_pipeline()

        if self._pipeline == "fallback":
            return self._fallback_diarization(vad_segments)

        try:
            import torchaudio
            
            # Load audio with torchaudio (workaround for torchcodec not working on Windows)
            # pyannote v4 expects either a file path or a dict with 'waveform' and 'sample_rate'
            waveform, sample_rate = torchaudio.load(str(audio_path))
            audio_input = {"waveform": waveform, "sample_rate": sample_rate}
            
            # Run diarization
            params = {}
            if num_speakers is not None:
                params["num_speakers"] = num_speakers
            elif self.min_speakers and self.max_speakers:
                params["min_speakers"] = self.min_speakers
                params["max_speakers"] = self.max_speakers

            diarization = self._pipeline(audio_input, **params)

            # Convert to list of segments
            # pyannote v4 returns DiarizeOutput dataclass, v3 returns Annotation directly
            segments = []
            if hasattr(diarization, 'speaker_diarization'):
                # pyannote v4: DiarizeOutput with speaker_diarization attribute
                annotation = diarization.speaker_diarization
            else:
                # pyannote v3: direct Annotation object
                annotation = diarization
            
            for turn, _, speaker in annotation.itertracks(yield_label=True):
                segments.append({
                    "start": turn.start,
                    "end": turn.end,
                    "speaker": speaker,
                })

            return self._merge_consecutive_segments(segments)

        except Exception as e:
            logger.error(f"Diarization failed: {e}")
            return self._fallback_diarization(vad_segments)

    def _fallback_diarization(
        self,
        vad_segments: Optional[list[tuple[float, float]]] = None,
    ) -> list[dict[str, Any]]:
        """Fallback when diarization model unavailable."""
        if not vad_segments:
            return []

        # Assign all segments to single speaker
        return [
            {
                "start": start,
                "end": end,
                "speaker": "SPEAKER_00",
            }
            for start, end in vad_segments
        ]

    def _merge_consecutive_segments(
        self,
        segments: list[dict[str, Any]],
        max_gap: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Merge consecutive segments from the same speaker."""
        if not segments:
            return []

        merged = [segments[0].copy()]

        for segment in segments[1:]:
            last = merged[-1]
            if (
                segment["speaker"] == last["speaker"]
                and segment["start"] - last["end"] <= max_gap
            ):
                last["end"] = segment["end"]
            else:
                merged.append(segment.copy())

        return merged

    def identify_roles(
        self,
        segments: list[dict[str, Any]],
        audio_path: str | Path,
    ) -> list[dict[str, Any]]:
        """
        Identify speaker roles (teacher/student/etc).

        Args:
            segments: Diarization segments
            audio_path: Path to audio file

        Returns:
            Segments with role annotations
        """
        # Calculate speaking time per speaker
        speaker_times = {}
        for seg in segments:
            speaker = seg["speaker"]
            duration = seg["end"] - seg["start"]
            speaker_times[speaker] = speaker_times.get(speaker, 0) + duration

        # Heuristic: speaker with most time is likely the teacher
        if speaker_times:
            main_speaker = max(speaker_times, key=speaker_times.get)
        else:
            main_speaker = None

        # Annotate roles
        for seg in segments:
            if seg["speaker"] == main_speaker:
                seg["role"] = "teacher"
            else:
                seg["role"] = "student"

        return segments
