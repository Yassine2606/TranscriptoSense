"""Keyword extraction module."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Optional

from loguru import logger

from src.core.config import LanguageConfig
from src.core.models import Keyword, TranscriptionResult


class KeywordExtractor:
    """Keyword extraction using various methods."""

    def __init__(
        self,
        method: str = "tfidf",
        languages_config: Optional[dict[str, LanguageConfig]] = None,
        top_k: int = 20,
    ):
        """
        Initialize keyword extractor.

        Args:
            method: Extraction method (tfidf, keybert)
            languages_config: Language configurations
            top_k: Number of top keywords to extract
        """
        self.method = method
        self.languages_config = languages_config or {}
        self.top_k = top_k

        self._keybert_model: Optional[Any] = None
        self._stopwords: set[str] = set()

        self._load_stopwords()

        logger.info(f"KeywordExtractor initialized with method: {method}")

    def _load_stopwords(self) -> None:
        """Load stopwords for all configured languages."""
        try:
            import nltk

            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords

            # French stopwords
            self._stopwords.update(stopwords.words("french"))

            # Add common words
            self._stopwords.update([
                "c'est", "j'ai", "qu'il", "qu'on", "n'est", "d'un", "d'une",
                "l'on", "s'il", "bien", "fait", "très", "tout", "tous", "cette",
                "donc", "aussi", "alors", "après", "avant", "depuis", "encore",
            ])

            # Arabic stopwords (basic)
            arabic_stopwords = [
                "في", "من", "إلى", "على", "هذا", "هذه", "ذلك", "تلك",
                "هو", "هي", "هم", "هن", "أنا", "أنت", "نحن", "أنتم",
                "و", "أو", "لكن", "إذا", "لأن", "حتى", "عند", "مع",
            ]
            self._stopwords.update(arabic_stopwords)

        except Exception as e:
            logger.warning(f"Failed to load stopwords: {e}")

    def _load_keybert(self) -> None:
        """Load KeyBERT model."""
        if self._keybert_model is not None:
            return

        try:
            from keybert import KeyBERT

            self._keybert_model = KeyBERT(
                model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            )
            logger.info("KeyBERT model loaded")
        except Exception as e:
            logger.warning(f"Failed to load KeyBERT: {e}")

    def extract(self, transcription: TranscriptionResult) -> list[Keyword]:
        """
        Extract keywords from transcription.

        Args:
            transcription: Transcription result

        Returns:
            List of extracted keywords
        """
        if self.method == "keybert":
            return self._extract_keybert(transcription)
        else:
            return self._extract_tfidf(transcription)

    def _extract_tfidf(self, transcription: TranscriptionResult) -> list[Keyword]:
        """Extract keywords using TF-IDF."""
        # Combine all text
        text = transcription.full_text

        # Tokenize and clean
        words = self._tokenize(text)

        # Count frequencies
        word_counts = Counter(words)

        # Calculate TF-IDF-like scores (simplified)
        total_words = sum(word_counts.values())
        keywords = []

        for word, count in word_counts.most_common(self.top_k * 2):
            if len(word) < 3:
                continue

            # Simple TF score
            tf = count / total_words

            # Boost for longer words (heuristic for IDF)
            idf_approx = 1 + (len(word) - 3) * 0.1

            score = tf * idf_approx

            keywords.append(
                Keyword(
                    text=word,
                    score=score,
                    frequency=count,
                )
            )

        # Sort by score and limit
        keywords.sort(key=lambda k: k.score, reverse=True)
        return keywords[: self.top_k]

    def _extract_keybert(self, transcription: TranscriptionResult) -> list[Keyword]:
        """Extract keywords using KeyBERT."""
        self._load_keybert()

        if self._keybert_model is None:
            return self._extract_tfidf(transcription)

        text = transcription.full_text

        try:
            # Extract keywords with KeyBERT
            results = self._keybert_model.extract_keywords(
                text,
                keyphrase_ngram_range=(1, 2),
                stop_words=list(self._stopwords),
                top_n=self.top_k,
                use_mmr=True,  # Maximal Marginal Relevance for diversity
                diversity=0.5,
            )

            keywords = []
            for word, score in results:
                # Count frequency in text
                frequency = text.lower().count(word.lower())

                keywords.append(
                    Keyword(
                        text=word,
                        score=score,
                        frequency=frequency,
                    )
                )

            return keywords

        except Exception as e:
            logger.error(f"KeyBERT extraction failed: {e}")
            return self._extract_tfidf(transcription)

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize and clean text."""
        # Convert to lowercase
        text = text.lower()

        # Remove punctuation (keep Arabic characters)
        text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)

        # Split into words
        words = text.split()

        # Filter stopwords and short words
        words = [
            w for w in words
            if w not in self._stopwords and len(w) >= 3
        ]

        return words
