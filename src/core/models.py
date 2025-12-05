"""Data models for TranscriptoSense pipeline."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class Language(str, Enum):
    """Supported languages."""

    FRENCH = "fr"
    ARABIC = "ar"
    DARIJA = "darija"
    UNKNOWN = "unknown"


class SpeakerRole(str, Enum):
    """Speaker roles in conversation."""

    TEACHER = "teacher"
    STUDENT = "student"
    MODERATOR = "moderator"
    PARTICIPANT = "participant"
    UNKNOWN = "unknown"


class SentimentLabel(str, Enum):
    """Sentiment labels."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class EntityType(str, Enum):
    """Named entity types."""

    PERSON = "PERSON"
    ORGANIZATION = "ORG"
    LOCATION = "LOC"
    DATE = "DATE"
    TIME = "TIME"
    MONEY = "MONEY"
    PERCENT = "PERCENT"
    MISC = "MISC"


class ActionPriority(str, Enum):
    """Action item priority levels."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Speaker(BaseModel):
    """Speaker information."""

    id: str = Field(..., description="Unique speaker identifier")
    label: str = Field(default="", description="Speaker label/name")
    role: SpeakerRole = Field(default=SpeakerRole.UNKNOWN, description="Speaker role")
    total_speaking_time: float = Field(default=0.0, description="Total speaking time in seconds")
    segment_count: int = Field(default=0, description="Number of speech segments")


class WordTimestamp(BaseModel):
    """Word-level timestamp."""

    word: str
    start: float
    end: float
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Segment(BaseModel):
    """Transcription segment with speaker and timing."""

    id: str = Field(..., description="Unique segment identifier")
    speaker_id: Optional[str] = Field(default=None, description="Speaker identifier")
    start: float = Field(..., description="Start time in seconds")
    end: float = Field(..., description="End time in seconds")
    text: str = Field(..., description="Transcribed text")
    language: Language = Field(default=Language.UNKNOWN, description="Detected language")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    words: list[WordTimestamp] = Field(default_factory=list, description="Word-level timestamps")
    is_code_switch: bool = Field(default=False, description="Contains code-switching")


class Entity(BaseModel):
    """Named entity."""

    text: str = Field(..., description="Entity text")
    type: EntityType = Field(..., description="Entity type")
    start_char: int = Field(..., description="Start character position")
    end_char: int = Field(..., description="End character position")
    segment_id: Optional[str] = Field(default=None, description="Source segment ID")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Keyword(BaseModel):
    """Extracted keyword."""

    text: str = Field(..., description="Keyword text")
    score: float = Field(..., description="Relevance score")
    frequency: int = Field(default=1, description="Occurrence count")


class Topic(BaseModel):
    """Detected topic."""

    id: str = Field(..., description="Topic identifier")
    label: str = Field(..., description="Topic label/name")
    keywords: list[str] = Field(default_factory=list, description="Topic keywords")
    segments: list[str] = Field(default_factory=list, description="Related segment IDs")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Relation(BaseModel):
    """Extracted relation (SVO/SRL)."""

    subject: str = Field(..., description="Subject of the relation")
    predicate: str = Field(..., description="Predicate/verb")
    object: str = Field(default="", description="Object of the relation")
    segment_id: Optional[str] = Field(default=None, description="Source segment ID")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Sentiment(BaseModel):
    """Sentiment analysis result."""

    label: SentimentLabel = Field(..., description="Sentiment label")
    score: float = Field(..., description="Confidence score")
    segment_id: Optional[str] = Field(default=None, description="Source segment ID")


class ActionItem(BaseModel):
    """Extracted action item/task."""

    id: str = Field(..., description="Unique action item identifier")
    text: str = Field(..., description="Action item description")
    assignee: Optional[str] = Field(default=None, description="Person responsible")
    due_date: Optional[datetime] = Field(default=None, description="Due date if mentioned")
    priority: ActionPriority = Field(default=ActionPriority.MEDIUM, description="Priority level")
    segment_id: Optional[str] = Field(default=None, description="Source segment ID")
    timestamp: Optional[float] = Field(default=None, description="Timestamp in audio")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Decision(BaseModel):
    """Extracted decision."""

    id: str = Field(..., description="Unique decision identifier")
    text: str = Field(..., description="Decision description")
    decision_maker: Optional[str] = Field(default=None, description="Who made the decision")
    segment_id: Optional[str] = Field(default=None, description="Source segment ID")
    timestamp: Optional[float] = Field(default=None, description="Timestamp in audio")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Quote(BaseModel):
    """Timestamped quote."""

    text: str = Field(..., description="Quote text")
    speaker_id: Optional[str] = Field(default=None, description="Speaker identifier")
    start: float = Field(..., description="Start time in seconds")
    end: float = Field(..., description="End time in seconds")
    segment_id: str = Field(..., description="Source segment ID")


class Summary(BaseModel):
    """Generated summary."""

    text: str = Field(..., description="Summary text")
    method: str = Field(..., description="Summarization method used")
    source_segments: list[str] = Field(default_factory=list, description="Source segment IDs")
    query: Optional[str] = Field(default=None, description="Query for query-focused summary")


class TranscriptionResult(BaseModel):
    """Result of audio transcription."""

    audio_duration: float = Field(..., description="Audio duration in seconds")
    speakers: list[Speaker] = Field(default_factory=list, description="Detected speakers")
    segments: list[Segment] = Field(default_factory=list, description="Transcription segments")
    full_text: str = Field(default="", description="Full transcription text")
    detected_languages: list[Language] = Field(default_factory=list, description="Languages detected")
    has_code_switching: bool = Field(default=False, description="Contains code-switching")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class SemanticResult(BaseModel):
    """Result of semantic analysis."""

    entities: list[Entity] = Field(default_factory=list, description="Named entities")
    keywords: list[Keyword] = Field(default_factory=list, description="Extracted keywords")
    topics: list[Topic] = Field(default_factory=list, description="Detected topics")
    relations: list[Relation] = Field(default_factory=list, description="Extracted relations")
    sentiments: list[Sentiment] = Field(default_factory=list, description="Sentiment analysis")
    overall_sentiment: Optional[Sentiment] = Field(default=None, description="Overall sentiment")
    action_items: list[ActionItem] = Field(default_factory=list, description="Action items")
    decisions: list[Decision] = Field(default_factory=list, description="Decisions")
    summaries: list[Summary] = Field(default_factory=list, description="Generated summaries")
    quotes: list[Quote] = Field(default_factory=list, description="Notable quotes")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class PipelineResult(BaseModel):
    """Complete pipeline result."""

    job_id: str = Field(..., description="Unique job identifier")
    status: str = Field(default="completed", description="Job status")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Creation timestamp")
    completed_at: Optional[datetime] = Field(default=None, description="Completion timestamp")
    audio_file: str = Field(..., description="Original audio filename")
    complexity_level: str = Field(default="silver", description="Pipeline complexity level used")
    transcription: Optional[TranscriptionResult] = Field(default=None, description="Transcription result")
    semantic: Optional[SemanticResult] = Field(default=None, description="Semantic analysis result")
    errors: list[str] = Field(default_factory=list, description="Any errors encountered")
    warnings: list[str] = Field(default_factory=list, description="Any warnings")
    processing_time: float = Field(default=0.0, description="Total processing time in seconds")
