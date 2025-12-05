"""Main pipeline orchestrator for TranscriptoSense."""
from __future__ import annotations

import os
import time
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# Suppress HuggingFace symlink warning on Windows (must be set before imports)
if not os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING"):
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Suppress torchcodec warning from pyannote.audio (not critical)
warnings.filterwarnings("ignore", message=".*torchcodec.*")

from loguru import logger

from src.core.config import PipelineConfig, get_config, LevelConfig
from src.core.models import (
    PipelineResult,
    TranscriptionResult,
    SemanticResult,
    Language,
)


class TranscriptoPipeline:
    """Main pipeline for audio transcription and semantic analysis."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        config_path: Optional[str] = None,
        complexity_level: Optional[str] = None,
    ):
        """
        Initialize the pipeline.

        Args:
            config: Pre-loaded configuration object
            config_path: Path to configuration YAML file
            complexity_level: Override default complexity level
        """
        self.config = config or get_config(config_path)
        self.complexity_level = complexity_level or self.config.default_level
        self.level_config = self.config.get_level_config(self.complexity_level)

        # Initialize components lazily
        self._audio_processor: Optional[Any] = None
        self._asr_engine: Optional[Any] = None
        self._semantic_analyzer: Optional[Any] = None
        self._exporter: Optional[Any] = None

        logger.info(f"Pipeline initialized with complexity level: {self.complexity_level}")

    @property
    def audio_processor(self) -> Any:
        """Get or initialize audio processor."""
        if self._audio_processor is None:
            from src.audio.processor import AudioProcessor

            self._audio_processor = AudioProcessor(
                config=self.level_config.audio,
                models_config=self.config.models,
            )
        return self._audio_processor

    @property
    def asr_engine(self) -> Any:
        """Get or initialize ASR engine."""
        if self._asr_engine is None:
            from src.asr.engine import ASREngine

            self._asr_engine = ASREngine(
                config=self.level_config.asr,
                models_config=self.config.models,
            )
        return self._asr_engine

    @property
    def semantic_analyzer(self) -> Any:
        """Get or initialize semantic analyzer."""
        if self._semantic_analyzer is None:
            from src.semantic.analyzer import SemanticAnalyzer

            self._semantic_analyzer = SemanticAnalyzer(
                config=self.level_config.semantic,
                languages_config=self.config.languages,
                models_config=self.config.models,
            )
        return self._semantic_analyzer

    @property
    def exporter(self) -> Any:
        """Get or initialize exporter."""
        if self._exporter is None:
            from src.export.exporter import Exporter

            self._exporter = Exporter(
                config=self.level_config.export,
                output_dir=self.config.server.results_dir,
            )
        return self._exporter

    def process(
        self,
        audio_path: str | Path,
        run_transcription: bool = True,
        run_semantic: bool = True,
        query: Optional[str] = None,
    ) -> PipelineResult:
        """
        Run the full pipeline on an audio file.

        Args:
            audio_path: Path to the audio file
            run_transcription: Whether to run transcription
            run_semantic: Whether to run semantic analysis
            query: Optional query for query-focused summarization

        Returns:
            PipelineResult with all outputs
        """
        start_time = time.time()
        job_id = str(uuid.uuid4())
        audio_path = Path(audio_path)

        logger.info(f"Starting pipeline job {job_id} for {audio_path.name}")

        result = PipelineResult(
            job_id=job_id,
            status="processing",
            audio_file=audio_path.name,
            complexity_level=self.complexity_level,
        )

        try:
            transcription_result = None
            semantic_result = None

            if run_transcription:
                transcription_result = self.transcribe(audio_path)
                result.transcription = transcription_result

            if run_semantic and transcription_result:
                semantic_result = self.analyze(transcription_result, query=query)
                result.semantic = semantic_result

            result.status = "completed"
            result.completed_at = datetime.utcnow()

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            result.status = "failed"
            result.errors.append(str(e))

        result.processing_time = time.time() - start_time
        logger.info(f"Pipeline job {job_id} completed in {result.processing_time:.2f}s")

        return result

    def transcribe(self, audio_path: str | Path) -> TranscriptionResult:
        """
        Transcribe audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            TranscriptionResult with segments and metadata
        """
        audio_path = Path(audio_path)
        logger.info(f"Transcribing: {audio_path.name}")

        # Process audio (VAD, diarization, noise reduction)
        processed_audio = self.audio_processor.process(audio_path)

        # Run ASR
        transcription = self.asr_engine.transcribe(
            audio_path=audio_path,
            audio_data=processed_audio,
        )

        return transcription

    def analyze(
        self,
        transcription: TranscriptionResult,
        query: Optional[str] = None,
    ) -> SemanticResult:
        """
        Run semantic analysis on transcription.

        Args:
            transcription: Transcription result to analyze
            query: Optional query for query-focused summarization

        Returns:
            SemanticResult with all semantic extractions
        """
        logger.info("Running semantic analysis")

        return self.semantic_analyzer.analyze(
            transcription=transcription,
            query=query,
        )

    def export(
        self,
        result: PipelineResult,
        formats: Optional[list[str]] = None,
        output_dir: Optional[str] = None,
    ) -> dict[str, Path]:
        """
        Export results to various formats.

        Args:
            result: Pipeline result to export
            formats: List of formats (json, docx, pdf, csv, ics)
            output_dir: Output directory

        Returns:
            Dictionary mapping format to output file path
        """
        formats = formats or self.level_config.export.formats
        return self.exporter.export(result, formats=formats, output_dir=output_dir)

    def set_complexity_level(self, level: str) -> None:
        """
        Change the complexity level and reinitialize components.

        Args:
            level: New complexity level
        """
        if level == self.complexity_level:
            return

        self.complexity_level = level
        self.level_config = self.config.get_level_config(level)

        # Reset lazy-loaded components
        self._audio_processor = None
        self._asr_engine = None
        self._semantic_analyzer = None
        self._exporter = None

        logger.info(f"Complexity level changed to: {level}")


class PipelineFactory:
    """Factory for creating pipeline instances."""

    _instances: dict[str, TranscriptoPipeline] = {}

    @classmethod
    def get_pipeline(
        cls,
        complexity_level: str = "silver",
        config_path: Optional[str] = None,
    ) -> TranscriptoPipeline:
        """
        Get or create a pipeline instance.

        Args:
            complexity_level: Pipeline complexity level
            config_path: Optional config file path

        Returns:
            TranscriptoPipeline instance
        """
        key = f"{complexity_level}:{config_path or 'default'}"
        if key not in cls._instances:
            cls._instances[key] = TranscriptoPipeline(
                config_path=config_path,
                complexity_level=complexity_level,
            )
        return cls._instances[key]

    @classmethod
    def clear_instances(cls) -> None:
        """Clear all cached pipeline instances."""
        cls._instances.clear()
