"""Named Entity Recognition module."""
from __future__ import annotations

import uuid
from typing import Any, Optional

from loguru import logger

from src.core.config import LanguageConfig
from src.core.models import Entity, EntityType, TranscriptionResult, Language


class NERExtractor:
    """Named Entity Recognition extractor."""

    def __init__(
        self,
        model: str = "spacy",
        languages_config: Optional[dict[str, LanguageConfig]] = None,
        device: str = "auto",
    ):
        """
        Initialize NER extractor.

        Args:
            model: NER model to use (spacy, camembert-ner, etc.)
            languages_config: Language configurations
            device: Device for inference
        """
        self.model_name = model
        self.languages_config = languages_config or {}
        self.device = device

        self._nlp_models: dict[str, Any] = {}
        self._transformer_model: Optional[Any] = None

        logger.info(f"NERExtractor initialized with model: {model}")

    def _load_spacy_model(self, language: str) -> Any:
        """Load spaCy model for a language."""
        if language in self._nlp_models:
            return self._nlp_models[language]

        try:
            import spacy

            lang_config = self.languages_config.get(language, LanguageConfig())
            model_name = lang_config.spacy_model

            if model_name:
                nlp = spacy.load(model_name)
                self._nlp_models[language] = nlp
                logger.info(f"Loaded spaCy model: {model_name}")
                return nlp
            else:
                # Fallback to basic model
                nlp = spacy.blank(language)
                self._nlp_models[language] = nlp
                return nlp
        except Exception as e:
            logger.warning(f"Failed to load spaCy model for {language}: {e}")
            return None

    def _load_transformer_model(self) -> None:
        """Load transformer-based NER model."""
        if self._transformer_model is not None:
            return

        try:
            from transformers import pipeline

            self._transformer_model = pipeline(
                "ner",
                model=self.model_name,
                device=0 if self.device == "cuda" else -1,
                aggregation_strategy="simple",
            )
            logger.info(f"Loaded transformer NER model: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to load transformer NER: {e}")

    def extract(self, transcription: TranscriptionResult) -> list[Entity]:
        """
        Extract named entities from transcription.

        Args:
            transcription: Transcription result

        Returns:
            List of extracted entities
        """
        entities = []

        if self.model_name == "spacy":
            entities = self._extract_with_spacy(transcription)
        elif "camembert" in self.model_name.lower():
            entities = self._extract_with_transformer(transcription)
        else:
            entities = self._extract_with_spacy(transcription)

        # Deduplicate entities
        entities = self._deduplicate(entities)

        return entities

    def _extract_with_spacy(self, transcription: TranscriptionResult) -> list[Entity]:
        """Extract entities using spaCy."""
        entities = []

        for segment in transcription.segments:
            # Determine language
            lang = "fr"  # Default
            if segment.language == Language.ARABIC:
                lang = "ar"

            nlp = self._load_spacy_model(lang)
            if nlp is None:
                continue

            try:
                doc = nlp(segment.text)

                for ent in doc.ents:
                    entity_type = self._map_entity_type(ent.label_)
                    entities.append(
                        Entity(
                            text=ent.text,
                            type=entity_type,
                            start_char=ent.start_char,
                            end_char=ent.end_char,
                            segment_id=segment.id,
                            confidence=0.9,  # spaCy doesn't provide confidence
                        )
                    )
            except Exception as e:
                logger.warning(f"SpaCy NER failed for segment {segment.id}: {e}")

        return entities

    def _extract_with_transformer(self, transcription: TranscriptionResult) -> list[Entity]:
        """Extract entities using transformer model."""
        self._load_transformer_model()
        if self._transformer_model is None:
            return []

        entities = []

        for segment in transcription.segments:
            try:
                results = self._transformer_model(segment.text)

                for ent in results:
                    entity_type = self._map_entity_type(ent["entity_group"])
                    entities.append(
                        Entity(
                            text=ent["word"],
                            type=entity_type,
                            start_char=ent["start"],
                            end_char=ent["end"],
                            segment_id=segment.id,
                            confidence=ent["score"],
                        )
                    )
            except Exception as e:
                logger.warning(f"Transformer NER failed for segment {segment.id}: {e}")

        return entities

    def _map_entity_type(self, label: str) -> EntityType:
        """Map model-specific labels to standard EntityType."""
        label = label.upper()

        mapping = {
            "PER": EntityType.PERSON,
            "PERSON": EntityType.PERSON,
            "LOC": EntityType.LOCATION,
            "GPE": EntityType.LOCATION,
            "LOCATION": EntityType.LOCATION,
            "ORG": EntityType.ORGANIZATION,
            "ORGANIZATION": EntityType.ORGANIZATION,
            "DATE": EntityType.DATE,
            "TIME": EntityType.TIME,
            "MONEY": EntityType.MONEY,
            "PERCENT": EntityType.PERCENT,
        }

        return mapping.get(label, EntityType.MISC)

    def _deduplicate(self, entities: list[Entity]) -> list[Entity]:
        """Remove duplicate entities."""
        seen = set()
        unique = []

        for entity in entities:
            key = (entity.text.lower(), entity.type)
            if key not in seen:
                seen.add(key)
                unique.append(entity)

        return unique
