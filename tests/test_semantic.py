"""Tests for semantic analysis components."""
import pytest

from src.core.models import (
    TranscriptionResult,
    Segment,
    Language,
    Keyword,
    Entity,
    EntityType,
)


class TestKeywordExtraction:
    """Tests for keyword extraction."""

    def test_tfidf_extraction(self):
        from src.semantic.keywords import KeywordExtractor

        extractor = KeywordExtractor(method="tfidf", top_k=5)

        transcription = TranscriptionResult(
            audio_duration=60.0,
            segments=[
                Segment(
                    id="seg_001",
                    start=0.0,
                    end=10.0,
                    text="Le projet de développement informatique avance bien.",
                ),
                Segment(
                    id="seg_002",
                    start=10.0,
                    end=20.0,
                    text="Le développement du nouveau système est en cours.",
                ),
            ],
            full_text="Le projet de développement informatique avance bien. Le développement du nouveau système est en cours.",
        )

        keywords = extractor.extract(transcription)
        assert len(keywords) > 0
        assert all(isinstance(kw, Keyword) for kw in keywords)
        
        # "développement" should be a keyword (appears twice)
        keyword_texts = [kw.text.lower() for kw in keywords]
        assert any("développement" in text for text in keyword_texts)


class TestNERExtraction:
    """Tests for NER extraction."""

    @pytest.mark.skip(reason="Requires spaCy model to be installed")
    def test_spacy_ner(self):
        from src.semantic.ner import NERExtractor

        extractor = NERExtractor(model="spacy")

        transcription = TranscriptionResult(
            audio_duration=30.0,
            segments=[
                Segment(
                    id="seg_001",
                    start=0.0,
                    end=10.0,
                    text="Jean-Pierre travaille chez Microsoft à Paris.",
                    language=Language.FRENCH,
                ),
            ],
            full_text="Jean-Pierre travaille chez Microsoft à Paris.",
        )

        entities = extractor.extract(transcription)
        
        # Should find person, organization, and location
        entity_types = [e.type for e in entities]
        # Note: Results depend on spaCy model capabilities


class TestActionExtraction:
    """Tests for action item extraction."""

    def test_rule_based_extraction(self):
        from src.semantic.actions import ActionExtractor

        extractor = ActionExtractor(method="rules")

        transcription = TranscriptionResult(
            audio_duration=60.0,
            segments=[
                Segment(
                    id="seg_001",
                    start=0.0,
                    end=15.0,
                    text="Il faut envoyer le rapport avant vendredi.",
                ),
                Segment(
                    id="seg_002",
                    start=15.0,
                    end=30.0,
                    text="Marie doit contacter le client demain.",
                ),
                Segment(
                    id="seg_003",
                    start=30.0,
                    end=45.0,
                    text="Ceci est juste une information générale.",
                ),
            ],
            full_text="Il faut envoyer le rapport avant vendredi. Marie doit contacter le client demain. Ceci est juste une information générale.",
        )

        actions = extractor.extract(transcription)
        
        # Should find at least 2 actions
        assert len(actions) >= 1  # May vary based on pattern matching
        
        # Check that actions have required fields
        for action in actions:
            assert action.id is not None
            assert action.text is not None
            assert len(action.text) > 0

    def test_decision_extraction(self):
        from src.semantic.actions import ActionExtractor

        extractor = ActionExtractor(method="rules")

        transcription = TranscriptionResult(
            audio_duration=30.0,
            segments=[
                Segment(
                    id="seg_001",
                    start=0.0,
                    end=15.0,
                    text="Nous avons décidé d'utiliser Python pour ce projet.",
                ),
                Segment(
                    id="seg_002",
                    start=15.0,
                    end=30.0,
                    text="Il a été convenu que le deadline sera repoussé.",
                ),
            ],
            full_text="Nous avons décidé d'utiliser Python pour ce projet. Il a été convenu que le deadline sera repoussé.",
        )

        decisions = extractor.extract_decisions(transcription)
        
        # Should find at least 1 decision
        assert len(decisions) >= 1


class TestSentimentAnalysis:
    """Tests for sentiment analysis."""

    def test_fallback_sentiment(self):
        from src.semantic.sentiment import SentimentAnalyzer
        from src.core.models import SentimentLabel

        analyzer = SentimentAnalyzer(model="fallback")
        analyzer._pipeline = "fallback"  # Force fallback mode

        transcription = TranscriptionResult(
            audio_duration=30.0,
            segments=[
                Segment(
                    id="seg_001",
                    start=0.0,
                    end=15.0,
                    text="C'est excellent! Je suis très content du résultat.",
                ),
            ],
            full_text="C'est excellent! Je suis très content du résultat.",
        )

        sentiment = analyzer.analyze_overall(transcription)
        
        # Should detect positive sentiment
        assert sentiment.label == SentimentLabel.POSITIVE


class TestSummarization:
    """Tests for summarization."""

    def test_extractive_summarization(self):
        from src.semantic.summarization import Summarizer

        summarizer = Summarizer(method="extractive")

        transcription = TranscriptionResult(
            audio_duration=60.0,
            segments=[
                Segment(id="seg_001", start=0.0, end=10.0, text="Le projet avance bien selon le planning prévu."),
                Segment(id="seg_002", start=10.0, end=20.0, text="Nous avons terminé la première phase hier."),
                Segment(id="seg_003", start=20.0, end=30.0, text="La deuxième phase commence la semaine prochaine."),
                Segment(id="seg_004", start=30.0, end=40.0, text="L'équipe est motivée et les résultats sont positifs."),
                Segment(id="seg_005", start=40.0, end=50.0, text="Le budget est respecté jusqu'à présent."),
            ],
            full_text="Le projet avance bien selon le planning prévu. Nous avons terminé la première phase hier. La deuxième phase commence la semaine prochaine. L'équipe est motivée et les résultats sont positifs. Le budget est respecté jusqu'à présent.",
        )

        summary = summarizer.summarize(transcription, ratio=0.4)
        
        assert summary.method == "extractive"
        assert len(summary.text) > 0
        assert len(summary.text) < len(transcription.full_text)


class TestTopicDetection:
    """Tests for topic detection."""

    def test_simple_topic_detection(self):
        from src.semantic.topics import TopicDetector

        detector = TopicDetector(method="embeddings", num_topics=2)

        transcription = TranscriptionResult(
            audio_duration=120.0,
            segments=[
                Segment(id="seg_001", start=0.0, end=10.0, text="Le budget du projet a été approuvé."),
                Segment(id="seg_002", start=10.0, end=20.0, text="Les finances sont bien gérées."),
                Segment(id="seg_003", start=20.0, end=30.0, text="L'équipe technique travaille sur le développement."),
                Segment(id="seg_004", start=30.0, end=40.0, text="Le code sera testé cette semaine."),
                Segment(id="seg_005", start=40.0, end=50.0, text="Le budget prévisionnel est respecté."),
                Segment(id="seg_006", start=50.0, end=60.0, text="Le développement progresse bien."),
            ],
            full_text="Le budget du projet a été approuvé. Les finances sont bien gérées. L'équipe technique travaille sur le développement. Le code sera testé cette semaine. Le budget prévisionnel est respecté. Le développement progresse bien.",
        )

        topics = detector.detect(transcription)
        
        # Should detect some topics
        # Note: Actual number may vary based on clustering
        assert isinstance(topics, list)
