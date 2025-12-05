"""
TranscriptoSense - Automatic transcription and semantic analysis of multilingual audio.

This package provides a complete pipeline for:
- Audio processing (VAD, diarization, noise reduction)
- Automatic Speech Recognition (ASR) using Whisper
- Semantic analysis (NER, keywords, topics, sentiment, actions)
- Export to multiple formats (JSON, DOCX, PDF, CSV, ICS)

Supported languages:
- French (fr)
- Arabic (ar)
- Moroccan Darija (darija)

Example usage:
    from src.core.pipeline import TranscriptoPipeline

    pipeline = TranscriptoPipeline(complexity_level="silver")
    result = pipeline.process("audio.wav")
    print(result.transcription.full_text)
"""

__version__ = "1.0.0"
__author__ = "TranscriptoSense Team"

from src.core.pipeline import TranscriptoPipeline
from src.core.models import PipelineResult, TranscriptionResult, SemanticResult

__all__ = [
    "TranscriptoPipeline",
    "PipelineResult",
    "TranscriptionResult",
    "SemanticResult",
    "__version__",
]
