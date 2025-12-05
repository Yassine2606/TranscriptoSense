"""ASR Engine for TranscriptoSense."""
from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
from dotenv import load_dotenv
from loguru import logger

from src.core.config import ASRConfig, ModelsConfig
from src.core.models import (
    Language,
    Segment,
    Speaker,
    TranscriptionResult,
    WordTimestamp,
)
from src.audio.processor import ProcessedAudio

# Load environment variables
load_dotenv()


class ASREngine:
    """Automatic Speech Recognition engine using Whisper."""

    def __init__(
        self,
        config: ASRConfig,
        models_config: ModelsConfig,
    ):
        """
        Initialize ASR engine.

        Args:
            config: ASR configuration
            models_config: Model configuration
        """
        self.config = config
        self.models_config = models_config

        self._model: Optional[Any] = None
        self._processor: Optional[Any] = None
        
        # Check if we should use API or local model
        self.use_api = os.getenv("ASR_PROVIDER", "local").lower() == "api"
        
        if self.use_api:
            logger.info("ASR Engine initialized with Hugging Face Inference API")
        else:
            logger.info(f"ASR Engine initialized with local model: {config.model}")

    @property
    def device(self) -> str:
        """Get device for inference."""
        if self.models_config.device == "auto":
            try:
                import torch

                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return self.models_config.device

    def _load_model(self) -> None:
        """Load the Whisper model."""
        if self._model is not None:
            return

        try:
            import whisper

            # Parse model name (e.g., "openai/whisper-medium" -> "medium")
            model_size = self.config.model.split("-")[-1]
            if model_size not in ["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"]:
                model_size = "medium"

            self._model = whisper.load_model(model_size, device=self.device)
            logger.info(f"Whisper model '{model_size}' loaded on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise

    def transcribe(
        self,
        audio_path: str | Path,
        audio_data: Optional[ProcessedAudio] = None,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """
        Transcribe audio file.

        Args:
            audio_path: Path to audio file
            audio_data: Pre-processed audio data
            language: Force specific language

        Returns:
            TranscriptionResult with segments and metadata
        """
        audio_path = Path(audio_path)
        logger.info(f"Transcribing: {audio_path.name}")

        # Use API or local model based on configuration
        if self.use_api:
            return self._transcribe_with_api(audio_path, audio_data, language)
        else:
            return self._transcribe_with_local_model(audio_path, audio_data, language)

    def _transcribe_with_api(
        self,
        audio_path: Path,
        audio_data: Optional[ProcessedAudio] = None,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe using free API (Groq or direct HF endpoint)."""
        
        # Try Groq first (fastest, free tier: 10,000+ mins/month)
        groq_key = os.getenv("GROQ_API_KEY")
        if groq_key:
            try:
                return self._transcribe_with_groq(audio_path, audio_data, language, groq_key)
            except Exception as e:
                logger.warning(f"Groq transcription failed: {e}")
        
        # Fallback to direct HF Inference endpoint (truly free)
        try:
            return self._transcribe_with_hf_direct(audio_path, audio_data, language)
        except Exception as e:
            logger.error(f"HF direct transcription failed: {e}")
            logger.info("Falling back to local model...")
            return self._transcribe_with_local_model(audio_path, audio_data, language)

    def _transcribe_with_groq(
        self,
        audio_path: Path,
        audio_data: Optional[ProcessedAudio] = None,
        language: Optional[str] = None,
        api_key: str = None,
    ) -> TranscriptionResult:
        """Transcribe using Groq API (very fast, free tier available)."""
        import httpx
        
        logger.info("Using Groq API for transcription (fast & free)...")
        
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()
        
        # Groq's Whisper endpoint
        # If no language specified, let Whisper auto-detect
        request_data = {"model": "whisper-large-v3"}
        if language and language not in ("auto", "unknown"):
            request_data["language"] = language
        
        response = httpx.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (audio_path.name, audio_bytes, "audio/flac")},
            data=request_data,
            timeout=120.0,
        )
        response.raise_for_status()
        result = response.json()
        
        full_text = result.get("text", "")
        logger.info(f"Groq transcription complete: {len(full_text)} characters")
        
        return self._build_transcription_result(
            full_text, audio_data, language, "groq", "whisper-large-v3"
        )

    def _transcribe_with_hf_direct(
        self,
        audio_path: Path,
        audio_data: Optional[ProcessedAudio] = None,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe using HF Inference API with direct serverless endpoint (free)."""
        import httpx
        
        hf_token = os.getenv("HF_TOKEN")
        if not hf_token:
            raise ValueError("HF_TOKEN not set. Required for API transcription.")
        
        logger.info("Using Hugging Face serverless API for transcription...")
        
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()
        
        # Use the new router endpoint with a specific provider
        # Try multiple models in order of preference
        models_to_try = [
            "https://api-inference.huggingface.co/models/openai/whisper-large-v3",
            "https://api-inference.huggingface.co/models/openai/whisper-medium",
            "https://api-inference.huggingface.co/models/facebook/wav2vec2-large-960h-lv60-self",
        ]
        
        last_error = None
        for api_url in models_to_try:
            try:
                response = httpx.post(
                    api_url,
                    headers={"Authorization": f"Bearer {hf_token}"},
                    content=audio_bytes,
                    timeout=180.0,
                )
                
                if response.status_code == 503:
                    # Model is loading, wait and retry
                    logger.info("Model is loading, waiting 30 seconds...")
                    import time
                    time.sleep(30)
                    response = httpx.post(
                        api_url,
                        headers={"Authorization": f"Bearer {hf_token}"},
                        content=audio_bytes,
                        timeout=180.0,
                    )
                
                if response.status_code in [410, 404, 500]:
                    logger.warning(f"Model unavailable: {api_url}")
                    continue
                    
                response.raise_for_status()
                result = response.json()
                
                full_text = result.get("text", "") if isinstance(result, dict) else str(result)
                logger.info(f"HF API transcription complete: {len(full_text)} characters")
                
                model_name = api_url.split("/")[-1]
                return self._build_transcription_result(
                    full_text, audio_data, language, "huggingface_serverless", model_name
                )
            except Exception as e:
                last_error = e
                logger.warning(f"Failed with {api_url}: {e}")
                continue
        
        raise last_error or Exception("All HF models failed")

    def _build_transcription_result(
        self,
        full_text: str,
        audio_data: Optional[ProcessedAudio],
        language: Optional[str],
        provider: str,
        model: str,
    ) -> TranscriptionResult:
        """Build TranscriptionResult from API response."""
        # Map language to valid enum value
        valid_languages = ["fr", "ar", "darija", "unknown"]
        segment_language = language if language in valid_languages else "fr"
        
        # Create a single segment (APIs don't always return timestamps)
        segment = Segment(
            id="seg_001",
            start=0.0,
            end=audio_data.duration if audio_data else 0.0,
            text=full_text.strip(),
            speaker=None,
            language=segment_language,
            confidence=0.9,
            words=[],
        )
        
        # Normalize text if configured
        if self.config.normalize_text:
            full_text = self._normalize_text(full_text)
            segment.text = self._normalize_text(segment.text)
        
        return TranscriptionResult(
            audio_duration=audio_data.duration if audio_data else 0.0,
            speakers=[],
            segments=[segment],
            full_text=full_text,
            detected_languages=[Language(segment_language)],
            has_code_switching=False,
            metadata={
                "model": model,
                "provider": provider,
            },
        )

    def _transcribe_with_local_model(
        self,
        audio_path: Path,
        audio_data: Optional[ProcessedAudio] = None,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe using local Whisper model."""
        self._load_model()

        # Build transcription options
        options = self._build_options(language)

        try:
            # Run Whisper
            result = self._model.transcribe(str(audio_path), **options)

            # Process results
            segments = self._process_segments(result, audio_data)
            speakers = self._extract_speakers(segments, audio_data)

            # Detect languages
            detected_languages = self._detect_languages(result, segments)

            # Build full text
            full_text = " ".join(seg.text for seg in segments)

            # Normalize text if configured
            if self.config.normalize_text:
                full_text = self._normalize_text(full_text)
                for seg in segments:
                    seg.text = self._normalize_text(seg.text)

            return TranscriptionResult(
                audio_duration=audio_data.duration if audio_data else result.get("duration", 0),
                speakers=speakers,
                segments=segments,
                full_text=full_text,
                detected_languages=detected_languages,
                has_code_switching=self._check_code_switching(segments),
                metadata={
                    "model": self.config.model,
                    "language_detected": result.get("language"),
                },
            )

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise

    def _build_options(self, language: Optional[str] = None) -> dict[str, Any]:
        """Build Whisper transcription options."""
        options = {
            "task": "transcribe",
            "verbose": False,
        }

        # Language
        if language:
            options["language"] = language
        elif len(self.config.languages) == 1:
            options["language"] = self.config.languages[0]

        # Word timestamps
        if self.config.word_timestamps:
            options["word_timestamps"] = True

        # Best of / beam size for quality
        options["best_of"] = 5
        options["beam_size"] = 5

        return options

    def _process_segments(
        self,
        result: dict[str, Any],
        audio_data: Optional[ProcessedAudio] = None,
    ) -> list[Segment]:
        """Process Whisper output into Segment objects."""
        segments = []

        for i, seg in enumerate(result.get("segments", [])):
            segment_id = str(uuid.uuid4())[:8]

            # Get word timestamps if available
            words = []
            if "words" in seg:
                words = [
                    WordTimestamp(
                        word=w["word"].strip(),
                        start=w["start"],
                        end=w["end"],
                        confidence=w.get("probability", 1.0),
                    )
                    for w in seg["words"]
                ]

            # Find speaker if diarization available
            speaker_id = None
            if audio_data and audio_data.speaker_segments:
                speaker_id = self._find_speaker(
                    seg["start"],
                    seg["end"],
                    audio_data.speaker_segments,
                )

            # Detect language for segment
            segment_language = self._detect_segment_language(seg["text"])

            segments.append(
                Segment(
                    id=segment_id,
                    speaker_id=speaker_id,
                    start=seg["start"],
                    end=seg["end"],
                    text=seg["text"].strip(),
                    language=segment_language,
                    confidence=seg.get("avg_logprob", 0) + 1,  # Normalize to 0-1
                    words=words,
                    is_code_switch=False,
                )
            )

        # Mark code-switching segments
        if self.config.handle_code_switching:
            segments = self._mark_code_switching(segments)

        return segments

    def _find_speaker(
        self,
        start: float,
        end: float,
        speaker_segments: list[dict[str, Any]],
    ) -> Optional[str]:
        """Find speaker for a time range using diarization."""
        best_overlap = 0
        best_speaker = None

        for diar_seg in speaker_segments:
            # Calculate overlap
            overlap_start = max(start, diar_seg["start"])
            overlap_end = min(end, diar_seg["end"])
            overlap = max(0, overlap_end - overlap_start)

            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = diar_seg["speaker"]

        return best_speaker

    def _extract_speakers(
        self,
        segments: list[Segment],
        audio_data: Optional[ProcessedAudio] = None,
    ) -> list[Speaker]:
        """Extract speaker information from segments."""
        speaker_stats: dict[str, dict] = {}

        for seg in segments:
            if seg.speaker_id:
                if seg.speaker_id not in speaker_stats:
                    speaker_stats[seg.speaker_id] = {
                        "total_time": 0,
                        "segment_count": 0,
                    }
                speaker_stats[seg.speaker_id]["total_time"] += seg.end - seg.start
                speaker_stats[seg.speaker_id]["segment_count"] += 1

        speakers = []
        for speaker_id, stats in speaker_stats.items():
            speakers.append(
                Speaker(
                    id=speaker_id,
                    label=speaker_id.replace("_", " ").title(),
                    total_speaking_time=stats["total_time"],
                    segment_count=stats["segment_count"],
                )
            )

        return speakers

    def _detect_languages(
        self,
        result: dict[str, Any],
        segments: list[Segment],
    ) -> list[Language]:
        """Detect languages used in the audio."""
        languages = set()

        # From Whisper detection
        detected = result.get("language", "")
        if detected == "fr":
            languages.add(Language.FRENCH)
        elif detected == "ar":
            languages.add(Language.ARABIC)

        # From segment analysis
        for seg in segments:
            if seg.language != Language.UNKNOWN:
                languages.add(seg.language)

        return list(languages) if languages else [Language.UNKNOWN]

    def _detect_segment_language(self, text: str) -> Language:
        """Detect language of a text segment."""
        # Arabic character range
        arabic_pattern = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+")
        # French accented characters
        french_pattern = re.compile(r"[àâäéèêëïîôùûüÿçœæ]", re.IGNORECASE)

        arabic_chars = len(arabic_pattern.findall(text))
        has_french_accents = bool(french_pattern.search(text))

        if arabic_chars > len(text) * 0.3:
            return Language.ARABIC
        elif has_french_accents or self._is_likely_french(text):
            return Language.FRENCH

        return Language.UNKNOWN

    def _is_likely_french(self, text: str) -> bool:
        """Check if text is likely French."""
        french_words = {
            "le", "la", "les", "de", "du", "des", "un", "une",
            "et", "est", "en", "que", "qui", "dans", "pour",
            "sur", "avec", "pas", "plus", "ce", "cette", "ces",
            "je", "tu", "il", "elle", "nous", "vous", "ils", "elles",
            "avoir", "être", "faire", "dire", "aller", "voir",
        }
        words = set(text.lower().split())
        overlap = len(words & french_words)
        return overlap >= 2

    def _check_code_switching(self, segments: list[Segment]) -> bool:
        """Check if transcription contains code-switching."""
        languages = set(seg.language for seg in segments if seg.language != Language.UNKNOWN)
        return len(languages) > 1

    def _mark_code_switching(self, segments: list[Segment]) -> list[Segment]:
        """Mark segments that contain code-switching."""
        for i, seg in enumerate(segments):
            # Check within segment for mixed scripts
            arabic_pattern = re.compile(r"[\u0600-\u06FF]+")
            latin_pattern = re.compile(r"[a-zA-ZàâäéèêëïîôùûüÿçœæÀÂÄÉÈÊËÏÎÔÙÛÜŸÇŒÆ]+")

            has_arabic = bool(arabic_pattern.search(seg.text))
            has_latin = bool(latin_pattern.search(seg.text))

            if has_arabic and has_latin:
                seg.is_code_switch = True

            # Check adjacent segments for language change
            if i > 0 and segments[i - 1].language != seg.language:
                if seg.language != Language.UNKNOWN and segments[i - 1].language != Language.UNKNOWN:
                    seg.is_code_switch = True

        return segments

    def _normalize_text(self, text: str) -> str:
        """Normalize transcribed text."""
        # Normalize whitespace
        text = " ".join(text.split())

        # Normalize quotes
        text = text.replace("''", '"').replace("``", '"')

        # Normalize numbers (basic)
        # In production, use more sophisticated normalization

        return text

    def transcribe_stream(
        self,
        audio_chunks: Any,
        chunk_callback: Optional[Any] = None,
    ) -> TranscriptionResult:
        """
        Transcribe audio stream (for streaming mode).

        Args:
            audio_chunks: Iterator of audio chunks
            chunk_callback: Callback for each transcribed chunk

        Returns:
            TranscriptionResult with all segments
        """
        # Placeholder for streaming implementation
        # In production, implement with faster-whisper or streaming model
        raise NotImplementedError("Streaming transcription not yet implemented")
