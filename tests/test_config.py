"""Tests for configuration module."""
import pytest
from pathlib import Path
import tempfile
import yaml

from src.core.config import (
    PipelineConfig,
    AudioConfig,
    ASRConfig,
    SemanticConfig,
    LevelConfig,
    get_config,
)


class TestAudioConfig:
    """Tests for AudioConfig."""

    def test_default_values(self):
        config = AudioConfig()
        assert config.vad_enabled is True
        assert config.vad_model == "silero"
        assert config.diarization_enabled is True
        assert config.noise_reduction is True

    def test_custom_values(self):
        config = AudioConfig(
            vad_enabled=False,
            diarization_model="custom/model",
            streaming_enabled=True,
        )
        assert config.vad_enabled is False
        assert config.diarization_model == "custom/model"
        assert config.streaming_enabled is True


class TestASRConfig:
    """Tests for ASRConfig."""

    def test_default_values(self):
        config = ASRConfig()
        assert config.model == "openai/whisper-medium"
        assert config.languages == ["fr", "ar"]
        assert config.timestamps is True
        assert config.word_timestamps is True

    def test_custom_languages(self):
        config = ASRConfig(languages=["fr", "en", "ar"])
        assert len(config.languages) == 3


class TestSemanticConfig:
    """Tests for SemanticConfig."""

    def test_default_values(self):
        config = SemanticConfig()
        assert config.topic_detection is True
        assert config.keyword_extraction is True
        assert config.ner_enabled is True
        assert config.sentiment_analysis is True
        assert config.action_items is True

    def test_disabled_features(self):
        config = SemanticConfig(
            topic_detection=False,
            sentiment_analysis=False,
            summarization=False,
        )
        assert config.topic_detection is False
        assert config.sentiment_analysis is False
        assert config.summarization is False


class TestLevelConfig:
    """Tests for LevelConfig."""

    def test_default_level(self):
        config = LevelConfig()
        assert config.description == ""
        assert isinstance(config.audio, AudioConfig)
        assert isinstance(config.asr, ASRConfig)
        assert isinstance(config.semantic, SemanticConfig)

    def test_custom_level(self):
        config = LevelConfig(
            description="Test level",
            audio=AudioConfig(vad_enabled=False),
            asr=ASRConfig(model="openai/whisper-small"),
        )
        assert config.description == "Test level"
        assert config.audio.vad_enabled is False
        assert config.asr.model == "openai/whisper-small"


class TestPipelineConfig:
    """Tests for PipelineConfig."""

    def test_get_level_config(self):
        config = get_config()  # Uses default config
        
        # Should have default levels
        assert "bronze" in config.levels or config.default_level == "silver"

    def test_from_yaml(self):
        # Create temp config file
        yaml_content = {
            "default_level": "silver",
            "levels": {
                "bronze": {
                    "description": "Basic level",
                    "audio": {"vad_enabled": True, "diarization_enabled": False},
                    "asr": {"model": "openai/whisper-small"},
                    "semantic": {"topic_detection": False},
                    "export": {"formats": ["json"]},
                },
                "silver": {
                    "description": "Standard level",
                    "audio": {"vad_enabled": True, "diarization_enabled": True},
                    "asr": {"model": "openai/whisper-medium"},
                    "semantic": {"topic_detection": True},
                    "export": {"formats": ["json", "docx"]},
                },
            },
            "languages": {
                "fr": {"spacy_model": "fr_core_news_lg"},
            },
            "server": {
                "host": "0.0.0.0",
                "port": 8000,
            },
            "models": {
                "cache_dir": "./models",
            },
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(yaml_content, f)
            temp_path = f.name

        try:
            config = PipelineConfig.from_yaml(temp_path)
            assert config.default_level == "silver"
            assert "bronze" in config.levels
            assert "silver" in config.levels
            assert config.levels["bronze"].audio.diarization_enabled is False
            assert config.levels["silver"].audio.diarization_enabled is True
        finally:
            Path(temp_path).unlink()

    def test_invalid_level(self):
        config = get_config()
        
        with pytest.raises(ValueError):
            config.get_level_config("nonexistent")
