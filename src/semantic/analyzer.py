"""Main semantic analyzer for TranscriptoSense."""
from __future__ import annotations

from typing import Any, Optional

from loguru import logger

from src.core.config import SemanticConfig, LanguageConfig, ModelsConfig
from src.core.models import (
    TranscriptionResult,
    SemanticResult,
    Entity,
    Keyword,
    Topic,
    Relation,
    Sentiment,
    SentimentLabel,
    ActionItem,
    Decision,
    Summary,
    Quote,
)


class SemanticAnalyzer:
    """Semantic analysis engine."""

    def __init__(
        self,
        config: SemanticConfig,
        languages_config: dict[str, LanguageConfig],
        models_config: ModelsConfig,
    ):
        """
        Initialize semantic analyzer.

        Args:
            config: Semantic analysis configuration
            languages_config: Language-specific configurations
            models_config: Model configuration
        """
        self.config = config
        self.languages_config = languages_config
        self.models_config = models_config

        # Lazy-loaded components
        self._ner_extractor: Optional[Any] = None
        self._keyword_extractor: Optional[Any] = None
        self._topic_detector: Optional[Any] = None
        self._sentiment_analyzer: Optional[Any] = None
        self._action_extractor: Optional[Any] = None
        self._summarizer: Optional[Any] = None
        self._relation_extractor: Optional[Any] = None

        logger.info("SemanticAnalyzer initialized")

    @property
    def ner_extractor(self) -> Any:
        """Get or initialize NER extractor."""
        if self._ner_extractor is None and self.config.ner_enabled:
            from src.semantic.ner import NERExtractor

            self._ner_extractor = NERExtractor(
                model=self.config.ner_model,
                languages_config=self.languages_config,
                device=self.models_config.device,
            )
        return self._ner_extractor

    @property
    def keyword_extractor(self) -> Any:
        """Get or initialize keyword extractor."""
        if self._keyword_extractor is None and self.config.keyword_extraction:
            from src.semantic.keywords import KeywordExtractor

            self._keyword_extractor = KeywordExtractor(
                method=self.config.keyword_method,
                languages_config=self.languages_config,
            )
        return self._keyword_extractor

    @property
    def topic_detector(self) -> Any:
        """Get or initialize topic detector."""
        if self._topic_detector is None and self.config.topic_detection:
            from src.semantic.topics import TopicDetector

            self._topic_detector = TopicDetector(
                method=self.config.topic_method,
                model=self.config.topic_model,
                device=self.models_config.device,
            )
        return self._topic_detector

    @property
    def sentiment_analyzer(self) -> Any:
        """Get or initialize sentiment analyzer."""
        if self._sentiment_analyzer is None and self.config.sentiment_analysis:
            from src.semantic.sentiment import SentimentAnalyzer as SentAnalyzer

            self._sentiment_analyzer = SentAnalyzer(
                model=self.config.sentiment_model,
                device=self.models_config.device,
                calibrated=self.config.sentiment_calibrated,
            )
        return self._sentiment_analyzer

    @property
    def action_extractor(self) -> Any:
        """Get or initialize action item extractor."""
        if self._action_extractor is None and self.config.action_items:
            from src.semantic.actions import ActionExtractor

            self._action_extractor = ActionExtractor(
                method=self.config.action_items_method,
                model=self.config.action_items_model,
                device=self.models_config.device,
            )
        return self._action_extractor

    @property
    def summarizer(self) -> Any:
        """Get or initialize summarizer."""
        if self._summarizer is None and self.config.summarization:
            from src.semantic.summarization import Summarizer

            self._summarizer = Summarizer(
                method=self.config.summarization_method,
                model=self.config.summarization_model,
                device=self.models_config.device,
            )
        return self._summarizer

    @property
    def relation_extractor(self) -> Any:
        """Get or initialize relation extractor."""
        if self._relation_extractor is None and self.config.relation_extraction:
            from src.semantic.relations import RelationExtractor

            self._relation_extractor = RelationExtractor(
                method=self.config.relation_method,
                device=self.models_config.device,
            )
        return self._relation_extractor

    def analyze(
        self,
        transcription: TranscriptionResult,
        query: Optional[str] = None,
    ) -> SemanticResult:
        """
        Run full semantic analysis on transcription.

        Args:
            transcription: Transcription result to analyze
            query: Optional query for query-focused summarization

        Returns:
            SemanticResult with all extractions
        """
        logger.info("Starting semantic analysis")

        result = SemanticResult()

        # Named Entity Recognition
        if self.config.ner_enabled and self.ner_extractor:
            result.entities = self.ner_extractor.extract(transcription)
            logger.info(f"Extracted {len(result.entities)} entities")

        # Keyword Extraction
        if self.config.keyword_extraction and self.keyword_extractor:
            result.keywords = self.keyword_extractor.extract(transcription)
            logger.info(f"Extracted {len(result.keywords)} keywords")

        # Topic Detection
        if self.config.topic_detection and self.topic_detector:
            result.topics = self.topic_detector.detect(transcription)
            logger.info(f"Detected {len(result.topics)} topics")

        # Relation Extraction
        if self.config.relation_extraction and self.relation_extractor:
            result.relations = self.relation_extractor.extract(transcription)
            logger.info(f"Extracted {len(result.relations)} relations")

        # Sentiment Analysis
        if self.config.sentiment_analysis and self.sentiment_analyzer:
            result.sentiments = self.sentiment_analyzer.analyze_segments(transcription)
            result.overall_sentiment = self.sentiment_analyzer.analyze_overall(transcription)
            logger.info(f"Analyzed sentiment for {len(result.sentiments)} segments")

        # Action Items
        if self.config.action_items and self.action_extractor:
            result.action_items = self.action_extractor.extract(transcription)
            logger.info(f"Extracted {len(result.action_items)} action items")

        # Decisions
        if self.config.decisions_extraction and self.action_extractor:
            result.decisions = self.action_extractor.extract_decisions(transcription)
            logger.info(f"Extracted {len(result.decisions)} decisions")

        # Summarization
        if self.config.summarization and self.summarizer:
            summaries = []
            # Main summary
            main_summary = self.summarizer.summarize(transcription)
            summaries.append(main_summary)

            # Query-focused summary
            if query and self.config.query_focused_summary:
                query_summary = self.summarizer.summarize(transcription, query=query)
                summaries.append(query_summary)

            result.summaries = summaries
            logger.info(f"Generated {len(summaries)} summaries")

        # Extract notable quotes
        result.quotes = self._extract_quotes(transcription)

        logger.info("Semantic analysis complete")
        return result

    def _extract_quotes(
        self,
        transcription: TranscriptionResult,
        max_quotes: int = 5,
    ) -> list[Quote]:
        """Extract notable/important quotes from transcription."""
        quotes = []

        for segment in transcription.segments:
            # Heuristics for notable quotes:
            # - Contains decision language
            # - Contains action items
            # - Contains important keywords

            importance_indicators = [
                "important", "crucial", "décision", "décidé", "action",
                "faire", "doit", "devons", "يجب", "مهم", "قرار",
            ]

            text_lower = segment.text.lower()
            is_notable = any(ind in text_lower for ind in importance_indicators)

            if is_notable and len(segment.text) > 20:
                quotes.append(
                    Quote(
                        text=segment.text,
                        speaker_id=segment.speaker_id,
                        start=segment.start,
                        end=segment.end,
                        segment_id=segment.id,
                    )
                )

        # Limit quotes
        return quotes[:max_quotes]
