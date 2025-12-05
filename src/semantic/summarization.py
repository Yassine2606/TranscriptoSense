"""Summarization module."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from loguru import logger

from src.core.models import Summary, TranscriptionResult


class Summarizer:
    """Text summarization for transcriptions."""

    def __init__(
        self,
        method: str = "extractive",
        model: str = "google/mt5-base",
        device: str = "auto",
        max_length: int = 200,
    ):
        """
        Initialize summarizer.

        Args:
            method: Summarization method (extractive, abstractive)
            model: Model for abstractive summarization
            device: Device for inference
            max_length: Maximum summary length
        """
        self.method = method
        self.model_name = model
        self.device = self._resolve_device(device)
        self.max_length = max_length

        self._abstractive_model: Optional[Any] = None
        self._embedder: Optional[Any] = None

        logger.info(f"Summarizer initialized with method: {method}")

    def _resolve_device(self, device: str) -> str:
        """Resolve device string."""
        if device == "auto":
            try:
                import torch

                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device

    def _load_abstractive_model(self) -> None:
        """Load abstractive summarization model."""
        if self._abstractive_model is not None:
            return

        try:
            from transformers import pipeline

            self._abstractive_model = pipeline(
                "summarization",
                model=self.model_name,
                device=0 if self.device == "cuda" else -1,
            )
            logger.info(f"Abstractive model loaded: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to load abstractive model: {e}")

    def _load_embedder(self) -> None:
        """Load sentence embedder for extractive summarization."""
        if self._embedder is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                device=self.device,
            )
            logger.info("Sentence embedder loaded for extractive summarization")
        except Exception as e:
            logger.warning(f"Failed to load embedder: {e}")

    def summarize(
        self,
        transcription: TranscriptionResult,
        query: Optional[str] = None,
        ratio: float = 0.3,
    ) -> Summary:
        """
        Generate summary of transcription.

        Args:
            transcription: Transcription to summarize
            query: Optional query for query-focused summarization
            ratio: Ratio of text to include in summary

        Returns:
            Summary object
        """
        if self.method == "abstractive":
            return self._abstractive_summarize(transcription, query)
        else:
            return self._extractive_summarize(transcription, query, ratio)

    def _extractive_summarize(
        self,
        transcription: TranscriptionResult,
        query: Optional[str] = None,
        ratio: float = 0.3,
    ) -> Summary:
        """Generate extractive summary."""
        self._load_embedder()

        # Get sentences
        sentences = [seg.text for seg in transcription.segments]

        if len(sentences) < 3:
            return Summary(
                text=" ".join(sentences),
                method="extractive",
                source_segments=[seg.id for seg in transcription.segments],
                query=query,
            )

        # Number of sentences to select
        num_sentences = max(1, int(len(sentences) * ratio))

        if self._embedder is not None:
            selected_indices = self._select_sentences_embeddings(
                sentences, query, num_sentences
            )
        else:
            selected_indices = self._select_sentences_tfidf(
                sentences, query, num_sentences
            )

        # Maintain original order
        selected_indices = sorted(selected_indices)

        # Build summary
        summary_sentences = [sentences[i] for i in selected_indices]
        source_segments = [transcription.segments[i].id for i in selected_indices]

        return Summary(
            text=" ".join(summary_sentences),
            method="extractive",
            source_segments=source_segments,
            query=query,
        )

    def _select_sentences_embeddings(
        self,
        sentences: list[str],
        query: Optional[str],
        num_sentences: int,
    ) -> list[int]:
        """Select sentences using embeddings."""
        embeddings = self._embedder.encode(sentences)

        if query:
            # Query-focused: select sentences most similar to query
            query_embedding = self._embedder.encode([query])[0]
            similarities = np.dot(embeddings, query_embedding)
            selected = similarities.argsort()[-num_sentences:][::-1]
        else:
            # General: select most central sentences
            # Calculate sentence centrality
            similarity_matrix = np.dot(embeddings, embeddings.T)
            centrality = similarity_matrix.sum(axis=1)
            selected = centrality.argsort()[-num_sentences:][::-1]

        return list(selected)

    def _select_sentences_tfidf(
        self,
        sentences: list[str],
        query: Optional[str],
        num_sentences: int,
    ) -> list[int]:
        """Select sentences using TF-IDF."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vectorizer = TfidfVectorizer()
            tfidf = vectorizer.fit_transform(sentences)

            if query:
                # Query-focused
                query_tfidf = vectorizer.transform([query])
                similarities = (tfidf @ query_tfidf.T).toarray().flatten()
                selected = similarities.argsort()[-num_sentences:][::-1]
            else:
                # Select by TF-IDF score sum
                scores = np.array(tfidf.sum(axis=1)).flatten()
                selected = scores.argsort()[-num_sentences:][::-1]

            return list(selected)

        except Exception:
            # Fallback: first N sentences
            return list(range(min(num_sentences, len(sentences))))

    def _abstractive_summarize(
        self,
        transcription: TranscriptionResult,
        query: Optional[str] = None,
    ) -> Summary:
        """Generate abstractive summary."""
        self._load_abstractive_model()

        if self._abstractive_model is None:
            return self._extractive_summarize(transcription, query)

        text = transcription.full_text

        # Add query context if provided
        if query:
            text = f"Question: {query}\n\nTexte: {text}"

        try:
            # Truncate if too long
            max_input = 1024
            if len(text) > max_input:
                text = text[:max_input]

            result = self._abstractive_model(
                text,
                max_length=self.max_length,
                min_length=30,
                do_sample=False,
            )

            summary_text = result[0]["summary_text"]

            return Summary(
                text=summary_text,
                method="abstractive",
                source_segments=[seg.id for seg in transcription.segments],
                query=query,
            )

        except Exception as e:
            logger.error(f"Abstractive summarization failed: {e}")
            return self._extractive_summarize(transcription, query)
