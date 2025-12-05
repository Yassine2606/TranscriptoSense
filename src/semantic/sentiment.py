"""Sentiment analysis module."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from loguru import logger

from src.core.models import (
    Sentiment,
    SentimentLabel,
    TranscriptionResult,
)


class SentimentAnalyzer:
    """Sentiment analysis using transformer models."""

    def __init__(
        self,
        model: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment",
        device: str = "auto",
        calibrated: bool = False,
    ):
        """
        Initialize sentiment analyzer.

        Args:
            model: Sentiment model to use
            device: Device for inference
            calibrated: Whether to apply calibration
        """
        self.model_name = model
        self.device = self._resolve_device(device)
        self.calibrated = calibrated

        self._pipeline: Optional[Any] = None
        self._calibration_params: dict[str, float] = {}

        logger.info(f"SentimentAnalyzer initialized with model: {model}")

    def _resolve_device(self, device: str) -> str:
        """Resolve device string."""
        if device == "auto":
            try:
                import torch

                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def _load_model(self) -> None:
        """Load sentiment analysis pipeline."""
        if self._pipeline is not None:
            return

        try:
            from transformers import pipeline

            self._pipeline = pipeline(
                "sentiment-analysis",
                model=self.model_name,
                device=0 if self.device == "cuda" else -1,
                top_k=None,
            )
            logger.info(f"Sentiment model loaded: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to load sentiment model: {e}")
            self._pipeline = "fallback"

    def analyze_segments(
        self,
        transcription: TranscriptionResult,
    ) -> list[Sentiment]:
        """
        Analyze sentiment for each segment.

        Args:
            transcription: Transcription result

        Returns:
            List of segment sentiments
        """
        self._load_model()
        sentiments = []

        for segment in transcription.segments:
            sentiment = self._analyze_text(segment.text)
            sentiment.segment_id = segment.id
            sentiments.append(sentiment)

        return sentiments

    def analyze_overall(
        self,
        transcription: TranscriptionResult,
    ) -> Sentiment:
        """
        Analyze overall sentiment of transcription.

        Args:
            transcription: Transcription result

        Returns:
            Overall sentiment
        """
        self._load_model()

        # Analyze full text or aggregate segment sentiments
        if len(transcription.full_text) < 5000:
            return self._analyze_text(transcription.full_text)

        # Aggregate segment sentiments
        sentiments = self.analyze_segments(transcription)
        return self._aggregate_sentiments(sentiments)

    def _analyze_text(self, text: str) -> Sentiment:
        """Analyze sentiment of a single text."""
        if self._pipeline == "fallback" or self._pipeline is None:
            return self._fallback_analysis(text)

        try:
            # Truncate long text
            max_length = 512
            if len(text) > max_length:
                text = text[:max_length]

            results = self._pipeline(text)

            # Parse results
            label_scores = {}
            for result in results[0] if isinstance(results[0], list) else [results[0]]:
                label = result["label"].lower()
                score = result["score"]
                label_scores[label] = score

            # Map to standard labels
            sentiment_label = self._map_label(label_scores)
            confidence = max(label_scores.values())

            # Apply calibration if enabled
            if self.calibrated:
                confidence = self._calibrate(confidence)

            return Sentiment(
                label=sentiment_label,
                score=confidence,
            )

        except Exception as e:
            logger.warning(f"Sentiment analysis failed: {e}")
            return self._fallback_analysis(text)

    def _map_label(self, label_scores: dict[str, float]) -> SentimentLabel:
        """Map model labels to standard sentiment labels."""
        # Common label mappings
        positive_labels = ["positive", "pos", "label_2", "5 stars", "4 stars"]
        negative_labels = ["negative", "neg", "label_0", "1 star", "2 stars"]

        best_label = max(label_scores, key=label_scores.get)

        if any(pl in best_label.lower() for pl in positive_labels):
            return SentimentLabel.POSITIVE
        elif any(nl in best_label.lower() for nl in negative_labels):
            return SentimentLabel.NEGATIVE
        else:
            return SentimentLabel.NEUTRAL

    def _fallback_analysis(self, text: str) -> Sentiment:
        """Simple rule-based fallback sentiment analysis."""
        positive_words = {
            "bon", "bien", "excellent", "super", "génial", "parfait", "content",
            "heureux", "satisfait", "positif", "bravo", "merci", "جيد", "ممتاز",
        }
        negative_words = {
            "mal", "mauvais", "terrible", "horrible", "nul", "problème", "difficile",
            "triste", "déçu", "négatif", "soucis", "سيء", "مشكلة",
        }

        text_lower = text.lower()
        words = set(text_lower.split())

        positive_count = len(words & positive_words)
        negative_count = len(words & negative_words)

        if positive_count > negative_count:
            return Sentiment(label=SentimentLabel.POSITIVE, score=0.6)
        elif negative_count > positive_count:
            return Sentiment(label=SentimentLabel.NEGATIVE, score=0.6)
        else:
            return Sentiment(label=SentimentLabel.NEUTRAL, score=0.5)

    def _aggregate_sentiments(
        self,
        sentiments: list[Sentiment],
    ) -> Sentiment:
        """Aggregate multiple sentiments into overall sentiment."""
        if not sentiments:
            return Sentiment(label=SentimentLabel.NEUTRAL, score=0.5)

        # Count labels
        label_counts = {
            SentimentLabel.POSITIVE: 0,
            SentimentLabel.NEGATIVE: 0,
            SentimentLabel.NEUTRAL: 0,
        }
        label_scores = {
            SentimentLabel.POSITIVE: [],
            SentimentLabel.NEGATIVE: [],
            SentimentLabel.NEUTRAL: [],
        }

        for sentiment in sentiments:
            label_counts[sentiment.label] += 1
            label_scores[sentiment.label].append(sentiment.score)

        # Find dominant sentiment
        dominant_label = max(label_counts, key=label_counts.get)

        # Calculate average score for dominant sentiment
        if label_scores[dominant_label]:
            avg_score = np.mean(label_scores[dominant_label])
        else:
            avg_score = 0.5

        return Sentiment(label=dominant_label, score=float(avg_score))

    def _calibrate(self, score: float) -> float:
        """Apply calibration to confidence score."""
        # Simple Platt scaling placeholder
        # In production, calibrate with held-out data
        return score
