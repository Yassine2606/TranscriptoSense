"""Tests for core models."""
import pytest
from datetime import datetime

from src.core.models import (
    Language,
    SpeakerRole,
    SentimentLabel,
    EntityType,
    ActionPriority,
    Speaker,
    Segment,
    Entity,
    Keyword,
    Topic,
    ActionItem,
    Decision,
    TranscriptionResult,
    SemanticResult,
    PipelineResult,
)


class TestLanguageEnum:
    """Tests for Language enum."""

    def test_language_values(self):
        assert Language.FRENCH.value == "fr"
        assert Language.ARABIC.value == "ar"
        assert Language.DARIJA.value == "darija"
        assert Language.UNKNOWN.value == "unknown"


class TestSpeaker:
    """Tests for Speaker model."""

    def test_speaker_creation(self):
        speaker = Speaker(
            id="SPEAKER_00",
            label="John Doe",
            role=SpeakerRole.TEACHER,
            total_speaking_time=120.5,
            segment_count=10,
        )
        assert speaker.id == "SPEAKER_00"
        assert speaker.label == "John Doe"
        assert speaker.role == SpeakerRole.TEACHER
        assert speaker.total_speaking_time == 120.5
        assert speaker.segment_count == 10

    def test_speaker_defaults(self):
        speaker = Speaker(id="SPEAKER_01")
        assert speaker.label == ""
        assert speaker.role == SpeakerRole.UNKNOWN
        assert speaker.total_speaking_time == 0.0
        assert speaker.segment_count == 0


class TestSegment:
    """Tests for Segment model."""

    def test_segment_creation(self):
        segment = Segment(
            id="seg_001",
            speaker_id="SPEAKER_00",
            start=0.0,
            end=5.5,
            text="Bonjour, comment ça va?",
            language=Language.FRENCH,
            confidence=0.95,
        )
        assert segment.id == "seg_001"
        assert segment.speaker_id == "SPEAKER_00"
        assert segment.start == 0.0
        assert segment.end == 5.5
        assert segment.text == "Bonjour, comment ça va?"
        assert segment.language == Language.FRENCH
        assert segment.confidence == 0.95
        assert segment.words == []
        assert segment.is_code_switch is False


class TestEntity:
    """Tests for Entity model."""

    def test_entity_creation(self):
        entity = Entity(
            text="Paris",
            type=EntityType.LOCATION,
            start_char=10,
            end_char=15,
            segment_id="seg_001",
            confidence=0.9,
        )
        assert entity.text == "Paris"
        assert entity.type == EntityType.LOCATION
        assert entity.start_char == 10
        assert entity.end_char == 15


class TestActionItem:
    """Tests for ActionItem model."""

    def test_action_item_creation(self):
        action = ActionItem(
            id="act_001",
            text="Envoyer le rapport",
            assignee="Marie",
            priority=ActionPriority.HIGH,
            confidence=0.85,
        )
        assert action.id == "act_001"
        assert action.text == "Envoyer le rapport"
        assert action.assignee == "Marie"
        assert action.priority == ActionPriority.HIGH
        assert action.due_date is None


class TestTranscriptionResult:
    """Tests for TranscriptionResult model."""

    def test_transcription_result_creation(self):
        result = TranscriptionResult(
            audio_duration=120.0,
            speakers=[Speaker(id="SPEAKER_00")],
            segments=[
                Segment(id="seg_001", start=0.0, end=5.0, text="Hello")
            ],
            full_text="Hello",
            detected_languages=[Language.FRENCH],
        )
        assert result.audio_duration == 120.0
        assert len(result.speakers) == 1
        assert len(result.segments) == 1
        assert result.full_text == "Hello"


class TestPipelineResult:
    """Tests for PipelineResult model."""

    def test_pipeline_result_creation(self):
        result = PipelineResult(
            job_id="test-job-123",
            audio_file="test.wav",
            complexity_level="silver",
        )
        assert result.job_id == "test-job-123"
        assert result.status == "completed"
        assert result.audio_file == "test.wav"
        assert result.complexity_level == "silver"
        assert result.transcription is None
        assert result.semantic is None
        assert result.errors == []

    def test_pipeline_result_with_data(self):
        transcription = TranscriptionResult(
            audio_duration=60.0,
            full_text="Test transcription",
        )
        semantic = SemanticResult(
            keywords=[Keyword(text="test", score=0.8, frequency=5)],
        )
        result = PipelineResult(
            job_id="test-job-456",
            audio_file="test.wav",
            transcription=transcription,
            semantic=semantic,
        )
        assert result.transcription is not None
        assert result.transcription.audio_duration == 60.0
        assert result.semantic is not None
        assert len(result.semantic.keywords) == 1
