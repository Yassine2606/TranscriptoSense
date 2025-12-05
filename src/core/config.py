"""Configuration management for TranscriptoSense pipeline."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class AudioConfig(BaseModel):
    """Audio processing configuration."""

    vad_enabled: bool = True
    vad_model: str = "silero"
    diarization_enabled: bool = True
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    speaker_roles: bool = False
    speaker_identification: bool = False
    noise_reduction: bool = True
    noise_reduction_model: str = "denoiser"
    streaming_enabled: bool = False
    chunk_size_ms: int = 1000


class ASRConfig(BaseModel):
    """ASR configuration."""

    model: str = "openai/whisper-medium"
    languages: list[str] = Field(default_factory=lambda: ["fr", "ar"])
    timestamps: bool = True
    word_timestamps: bool = True
    punctuation: bool = True
    normalize_text: bool = True
    transliterate_ar_to_fr: bool = False
    handle_code_switching: bool = False
    streaming: bool = False
    low_latency: bool = False
    confidence_scores: bool = False


class SemanticConfig(BaseModel):
    """Semantic analysis configuration."""

    topic_detection: bool = True
    topic_method: str = "embeddings"
    topic_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    topic_drift_detection: bool = False
    keyword_extraction: bool = True
    keyword_method: str = "keybert"
    ner_enabled: bool = True
    ner_model: str = "spacy"
    ner_continual_learning: bool = False
    relation_extraction: bool = False
    relation_method: str = "srl"
    sentiment_analysis: bool = True
    sentiment_model: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    sentiment_calibrated: bool = False
    action_items: bool = True
    action_items_method: str = "classifier"
    action_items_model: str = "custom/action-classifier"
    decisions_extraction: bool = False
    summarization: bool = True
    summarization_method: str = "extractive"
    summarization_model: str = "google/mt5-base"
    query_focused_summary: bool = False
    incremental_summary: bool = False


class ExportConfig(BaseModel):
    """Export configuration."""

    formats: list[str] = Field(default_factory=lambda: ["json", "docx", "pdf"])


class MonitoringConfig(BaseModel):
    """Monitoring configuration."""

    drift_detection: bool = False
    performance_tracking: bool = False
    error_recovery: bool = False
    fallback_models: bool = False


class LevelConfig(BaseModel):
    """Configuration for a complexity level."""

    description: str = ""
    audio: AudioConfig = Field(default_factory=AudioConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    semantic: SemanticConfig = Field(default_factory=SemanticConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)


class LanguageConfig(BaseModel):
    """Language-specific configuration."""

    spacy_model: Optional[str] = None
    stopwords: str = "french"
    date_format: str = "%d/%m/%Y"
    transliteration_enabled: bool = False
    fallback_to: Optional[str] = None


class ServerConfig(BaseModel):
    """Server configuration."""

    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    max_file_size_mb: int = 500
    temp_dir: str = "./temp"
    results_dir: str = "./results"


class ModelsConfig(BaseModel):
    """Model configuration."""

    cache_dir: str = "./models"
    device: str = "auto"
    precision: str = "float16"


class PipelineConfig(BaseSettings):
    """Main pipeline configuration."""

    default_level: str = "silver"
    levels: dict[str, LevelConfig] = Field(default_factory=dict)
    languages: dict[str, LanguageConfig] = Field(default_factory=dict)
    server: ServerConfig = Field(default_factory=ServerConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        """Load configuration from YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        # Parse levels
        levels = {}
        for level_name, level_data in data.get("levels", {}).items():
            levels[level_name] = LevelConfig(
                description=level_data.get("description", ""),
                audio=AudioConfig(**level_data.get("audio", {})),
                asr=ASRConfig(**level_data.get("asr", {})),
                semantic=SemanticConfig(**level_data.get("semantic", {})),
                export=ExportConfig(**level_data.get("export", {})),
                monitoring=MonitoringConfig(**level_data.get("monitoring", {})),
            )

        # Parse languages
        languages = {}
        for lang_name, lang_data in data.get("languages", {}).items():
            languages[lang_name] = LanguageConfig(**lang_data)

        return cls(
            default_level=data.get("default_level", "silver"),
            levels=levels,
            languages=languages,
            server=ServerConfig(**data.get("server", {})),
            models=ModelsConfig(**data.get("models", {})),
        )

    def get_level_config(self, level: Optional[str] = None) -> LevelConfig:
        """Get configuration for a specific complexity level."""
        level = level or self.default_level
        if level not in self.levels:
            available = list(self.levels.keys())
            raise ValueError(f"Unknown level '{level}'. Available: {available}")
        return self.levels[level]

    def get_language_config(self, language: str) -> LanguageConfig:
        """Get configuration for a specific language."""
        if language in self.languages:
            return self.languages[language]
        # Return default config
        return LanguageConfig()


def get_config(config_path: Optional[str] = None) -> PipelineConfig:
    """Get pipeline configuration, loading from file or using defaults."""
    if config_path is None:
        # Try default locations
        default_paths = [
            Path("config/pipeline.yaml"),
            Path("../config/pipeline.yaml"),
            Path(__file__).parent.parent.parent / "config" / "pipeline.yaml",
        ]
        for path in default_paths:
            if path.exists():
                return PipelineConfig.from_yaml(path)

        # Return default config if no file found
        return _create_default_config()

    return PipelineConfig.from_yaml(config_path)


def _create_default_config() -> PipelineConfig:
    """Create default configuration."""
    return PipelineConfig(
        default_level="silver",
        levels={
            "bronze": LevelConfig(
                description="Baseline ASR + simple rule-based semantic extraction",
                audio=AudioConfig(diarization_enabled=False, noise_reduction=False),
                asr=ASRConfig(model="openai/whisper-small", word_timestamps=False),
                semantic=SemanticConfig(
                    topic_detection=False,
                    keyword_method="tfidf",
                    relation_extraction=False,
                    sentiment_analysis=False,
                    action_items_method="rules",
                    summarization=False,
                ),
                export=ExportConfig(formats=["json", "docx"]),
            ),
            "silver": LevelConfig(
                description="Improved diarization, embeddings, NER/keywords",
                audio=AudioConfig(),
                asr=ASRConfig(),
                semantic=SemanticConfig(),
                export=ExportConfig(formats=["json", "docx", "pdf"]),
            ),
            "gold": LevelConfig(
                description="SRL/SVO, fine-tuned action item classification",
                audio=AudioConfig(speaker_roles=True),
                asr=ASRConfig(
                    model="openai/whisper-large-v3",
                    transliterate_ar_to_fr=True,
                    handle_code_switching=True,
                ),
                semantic=SemanticConfig(
                    topic_method="clustering",
                    relation_extraction=True,
                    sentiment_calibrated=True,
                    action_items_method="finetuned",
                    decisions_extraction=True,
                    summarization_method="abstractive",
                    query_focused_summary=True,
                ),
                export=ExportConfig(formats=["json", "docx", "pdf", "csv", "ics"]),
            ),
            "platinum": LevelConfig(
                description="Streaming, drift detection, continual learning",
                audio=AudioConfig(
                    speaker_roles=True,
                    speaker_identification=True,
                    streaming_enabled=True,
                ),
                asr=ASRConfig(
                    model="openai/whisper-large-v3",
                    transliterate_ar_to_fr=True,
                    handle_code_switching=True,
                    streaming=True,
                    low_latency=True,
                    confidence_scores=True,
                ),
                semantic=SemanticConfig(
                    topic_method="online_clustering",
                    topic_drift_detection=True,
                    ner_continual_learning=True,
                    relation_extraction=True,
                    sentiment_calibrated=True,
                    action_items_method="finetuned",
                    decisions_extraction=True,
                    summarization_method="abstractive",
                    query_focused_summary=True,
                    incremental_summary=True,
                ),
                export=ExportConfig(formats=["json", "docx", "pdf", "csv", "ics"]),
                monitoring=MonitoringConfig(
                    drift_detection=True,
                    performance_tracking=True,
                    error_recovery=True,
                    fallback_models=True,
                ),
            ),
        },
        languages={
            "fr": LanguageConfig(spacy_model="fr_core_news_lg", stopwords="french"),
            "ar": LanguageConfig(
                spacy_model=None,
                stopwords="arabic",
                date_format="%Y/%m/%d",
                transliteration_enabled=True,
            ),
            "darija": LanguageConfig(
                spacy_model=None,
                stopwords="arabic",
                fallback_to="ar",
            ),
        },
        server=ServerConfig(),
        models=ModelsConfig(),
    )
