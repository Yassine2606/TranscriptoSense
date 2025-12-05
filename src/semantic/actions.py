"""Action item and decision extraction module."""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta
from typing import Any, Optional

from loguru import logger

from src.core.models import (
    ActionItem,
    ActionPriority,
    Decision,
    TranscriptionResult,
)


class ActionExtractor:
    """Extract action items and decisions from transcriptions."""

    def __init__(
        self,
        method: str = "rules",
        model: Optional[str] = None,
        device: str = "auto",
    ):
        """
        Initialize action extractor.

        Args:
            method: Extraction method (rules, classifier, finetuned)
            model: Model for ML-based extraction
            device: Device for inference
        """
        self.method = method
        self.model_name = model
        self.device = device

        self._classifier: Optional[Any] = None

        # Action item patterns (French + Arabic)
        self.action_patterns = [
            # French patterns
            r"(?:il faut|nous devons|je dois|tu dois|vous devez|on doit)\s+(.+?)(?:\.|$)",
            r"(?:à faire|action|tâche)\s*[:\-]?\s*(.+?)(?:\.|$)",
            r"(?:préparer|envoyer|contacter|appeler|écrire|faire|finir|terminer|commencer)\s+(.+?)(?:\.|$)",
            r"(?:n'oubliez pas de|pensez à|rappelez-vous de)\s+(.+?)(?:\.|$)",
            r"(?:deadline|délai|échéance|pour le|avant le)\s+(.+?)(?:\.|$)",
            # Arabic patterns
            r"(?:يجب أن|علينا أن|لازم)\s+(.+?)(?:\.|$)",
            r"(?:مهمة|عمل)\s*[:\-]?\s*(.+?)(?:\.|$)",
        ]

        # Decision patterns
        self.decision_patterns = [
            # French patterns
            r"(?:nous avons décidé|j'ai décidé|on a décidé|la décision est)\s+(.+?)(?:\.|$)",
            r"(?:il a été convenu|nous sommes d'accord|accord sur)\s+(.+?)(?:\.|$)",
            r"(?:le choix est|nous choisissons|on opte pour)\s+(.+?)(?:\.|$)",
            r"(?:finalement|en conclusion|donc|ainsi)\s+(.+?)(?:\.|$)",
            # Arabic patterns
            r"(?:قررنا|القرار هو|تم الاتفاق)\s+(.+?)(?:\.|$)",
        ]

        # Priority indicators
        self.priority_indicators = {
            ActionPriority.HIGH: [
                "urgent", "urgente", "immédiat", "prioritaire", "critique",
                "asap", "tout de suite", "عاجل", "فوري",
            ],
            ActionPriority.LOW: [
                "quand possible", "éventuellement", "si possible", "plus tard",
                "optionnel", "لاحقا", "إذا أمكن",
            ],
        }

        logger.info(f"ActionExtractor initialized with method: {method}")

    def _load_classifier(self) -> None:
        """Load ML classifier for action detection."""
        if self._classifier is not None:
            return

        if self.method == "finetuned" and self.model_name:
            try:
                from transformers import pipeline

                self._classifier = pipeline(
                    "text-classification",
                    model=self.model_name,
                    device=0 if self.device == "cuda" else -1,
                )
                logger.info(f"Action classifier loaded: {self.model_name}")
            except Exception as e:
                logger.warning(f"Failed to load classifier: {e}")

    def extract(self, transcription: TranscriptionResult) -> list[ActionItem]:
        """
        Extract action items from transcription.

        Args:
            transcription: Transcription result

        Returns:
            List of extracted action items
        """
        if self.method == "rules":
            return self._extract_rules(transcription)
        elif self.method == "classifier":
            return self._extract_classifier(transcription)
        else:
            return self._extract_finetuned(transcription)

    def _extract_rules(self, transcription: TranscriptionResult) -> list[ActionItem]:
        """Extract action items using rule-based patterns."""
        actions = []

        for segment in transcription.segments:
            text = segment.text

            for pattern in self.action_patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)

                for match in matches:
                    action_text = match.group(1).strip()

                    if len(action_text) < 5:
                        continue

                    # Determine priority
                    priority = self._determine_priority(text)

                    # Extract assignee
                    assignee = self._extract_assignee(text)

                    # Extract due date
                    due_date = self._extract_due_date(text)

                    actions.append(
                        ActionItem(
                            id=str(uuid.uuid4())[:8],
                            text=action_text,
                            assignee=assignee,
                            due_date=due_date,
                            priority=priority,
                            segment_id=segment.id,
                            timestamp=segment.start,
                            confidence=0.7,
                        )
                    )

        # Deduplicate
        return self._deduplicate_actions(actions)

    def _extract_classifier(self, transcription: TranscriptionResult) -> list[ActionItem]:
        """Extract action items using zero-shot classification."""
        try:
            from transformers import pipeline

            classifier = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=0 if self.device == "cuda" else -1,
            )

            candidate_labels = ["action item", "task", "information", "opinion"]
            actions = []

            for segment in transcription.segments:
                result = classifier(segment.text, candidate_labels)

                # Check if classified as action/task
                label_scores = dict(zip(result["labels"], result["scores"]))
                action_score = label_scores.get("action item", 0) + label_scores.get("task", 0)

                if action_score > 0.5:
                    actions.append(
                        ActionItem(
                            id=str(uuid.uuid4())[:8],
                            text=segment.text,
                            priority=self._determine_priority(segment.text),
                            segment_id=segment.id,
                            timestamp=segment.start,
                            confidence=action_score,
                        )
                    )

            return actions

        except Exception as e:
            logger.warning(f"Classifier extraction failed: {e}")
            return self._extract_rules(transcription)

    def _extract_finetuned(self, transcription: TranscriptionResult) -> list[ActionItem]:
        """Extract action items using fine-tuned model."""
        self._load_classifier()

        if self._classifier is None:
            return self._extract_classifier(transcription)

        actions = []

        for segment in transcription.segments:
            result = self._classifier(segment.text)

            if result[0]["label"] == "ACTION" and result[0]["score"] > 0.5:
                actions.append(
                    ActionItem(
                        id=str(uuid.uuid4())[:8],
                        text=segment.text,
                        priority=self._determine_priority(segment.text),
                        segment_id=segment.id,
                        timestamp=segment.start,
                        confidence=result[0]["score"],
                    )
                )

        return actions

    def extract_decisions(self, transcription: TranscriptionResult) -> list[Decision]:
        """
        Extract decisions from transcription.

        Args:
            transcription: Transcription result

        Returns:
            List of extracted decisions
        """
        decisions = []

        for segment in transcription.segments:
            text = segment.text

            for pattern in self.decision_patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)

                for match in matches:
                    decision_text = match.group(1).strip()

                    if len(decision_text) < 5:
                        continue

                    # Extract decision maker
                    decision_maker = self._extract_decision_maker(text, segment.speaker_id)

                    decisions.append(
                        Decision(
                            id=str(uuid.uuid4())[:8],
                            text=decision_text,
                            decision_maker=decision_maker,
                            segment_id=segment.id,
                            timestamp=segment.start,
                            confidence=0.7,
                        )
                    )

        return self._deduplicate_decisions(decisions)

    def _determine_priority(self, text: str) -> ActionPriority:
        """Determine priority from text."""
        text_lower = text.lower()

        for priority, indicators in self.priority_indicators.items():
            if any(ind in text_lower for ind in indicators):
                return priority

        return ActionPriority.MEDIUM

    def _extract_assignee(self, text: str) -> Optional[str]:
        """Extract assignee from text."""
        patterns = [
            r"(?:pour|à|assigné à|confié à)\s+(\w+)",
            r"(\w+)\s+(?:doit|devra|va)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                assignee = match.group(1)
                # Filter common non-name words
                if assignee.lower() not in ["il", "elle", "on", "nous", "vous", "ils", "elles"]:
                    return assignee

        return None

    def _extract_due_date(self, text: str) -> Optional[datetime]:
        """Extract due date from text."""
        today = datetime.now()

        # Relative dates
        if "demain" in text.lower() or "غدا" in text:
            return today + timedelta(days=1)
        if "cette semaine" in text.lower() or "هذا الأسبوع" in text:
            return today + timedelta(days=(7 - today.weekday()))
        if "la semaine prochaine" in text.lower() or "الأسبوع القادم" in text:
            return today + timedelta(days=(14 - today.weekday()))

        # Date patterns
        date_patterns = [
            r"(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})",
            r"le\s+(\d{1,2})\s+(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)",
        ]

        for pattern in date_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    # Parse date (simplified)
                    if len(match.groups()) == 3:
                        day, month, year = match.groups()
                        if len(year) == 2:
                            year = "20" + year
                        return datetime(int(year), int(month), int(day))
                except Exception:
                    pass

        return None

    def _extract_decision_maker(
        self,
        text: str,
        speaker_id: Optional[str],
    ) -> Optional[str]:
        """Extract who made the decision."""
        patterns = [
            r"(?:j'ai|je)\s+décid",
            r"(\w+)\s+a\s+décidé",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                if match.groups():
                    return match.group(1)
                return speaker_id

        return speaker_id

    def _deduplicate_actions(self, actions: list[ActionItem]) -> list[ActionItem]:
        """Remove duplicate action items."""
        seen = set()
        unique = []

        for action in actions:
            key = action.text.lower()[:50]
            if key not in seen:
                seen.add(key)
                unique.append(action)

        return unique

    def _deduplicate_decisions(self, decisions: list[Decision]) -> list[Decision]:
        """Remove duplicate decisions."""
        seen = set()
        unique = []

        for decision in decisions:
            key = decision.text.lower()[:50]
            if key not in seen:
                seen.add(key)
                unique.append(decision)

        return unique
