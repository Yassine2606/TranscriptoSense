"""Relation extraction module (SVO/SRL)."""
from __future__ import annotations

from typing import Any, Optional

from loguru import logger

from src.core.models import Relation, TranscriptionResult


class RelationExtractor:
    """Extract relations (Subject-Verb-Object) from text."""

    def __init__(
        self,
        method: str = "srl",
        device: str = "auto",
    ):
        """
        Initialize relation extractor.

        Args:
            method: Extraction method (srl, rules)
            device: Device for inference
        """
        self.method = method
        self.device = device

        self._srl_model: Optional[Any] = None
        self._nlp: Optional[Any] = None

        logger.info(f"RelationExtractor initialized with method: {method}")

    def _load_spacy(self) -> None:
        """Load spaCy model."""
        if self._nlp is not None:
            return

        try:
            import spacy

            self._nlp = spacy.load("fr_core_news_lg")
            logger.info("SpaCy model loaded for relation extraction")
        except Exception as e:
            logger.warning(f"Failed to load spaCy: {e}")

    def extract(self, transcription: TranscriptionResult) -> list[Relation]:
        """
        Extract relations from transcription.

        Args:
            transcription: Transcription result

        Returns:
            List of extracted relations
        """
        if self.method == "srl":
            return self._extract_srl(transcription)
        else:
            return self._extract_dependency(transcription)

    def _extract_srl(self, transcription: TranscriptionResult) -> list[Relation]:
        """Extract relations using SRL (placeholder for AllenNLP)."""
        # SRL models like AllenNLP are complex to integrate
        # Fallback to dependency parsing
        return self._extract_dependency(transcription)

    def _extract_dependency(self, transcription: TranscriptionResult) -> list[Relation]:
        """Extract relations using dependency parsing."""
        self._load_spacy()

        if self._nlp is None:
            return []

        relations = []

        for segment in transcription.segments:
            try:
                doc = self._nlp(segment.text)

                for sent in doc.sents:
                    # Find main verb and its subject/object
                    for token in sent:
                        if token.pos_ == "VERB":
                            subject = None
                            obj = None

                            for child in token.children:
                                if child.dep_ in ("nsubj", "nsubj:pass"):
                                    subject = self._get_span(child)
                                elif child.dep_ in ("dobj", "obj", "iobj"):
                                    obj = self._get_span(child)

                            if subject:
                                relations.append(
                                    Relation(
                                        subject=subject,
                                        predicate=token.lemma_,
                                        object=obj or "",
                                        segment_id=segment.id,
                                        confidence=0.7,
                                    )
                                )

            except Exception as e:
                logger.warning(f"Relation extraction failed for segment {segment.id}: {e}")

        return relations

    def _get_span(self, token: Any) -> str:
        """Get the full span for a token including its children."""
        # Get the subtree of the token
        subtree = list(token.subtree)
        if subtree:
            start = min(t.i for t in subtree)
            end = max(t.i for t in subtree) + 1
            return token.doc[start:end].text
        return token.text
