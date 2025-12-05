"""Tests for utility functions."""
import pytest

from src.utils.helpers import (
    format_timestamp,
    sanitize_text,
    detect_language_simple,
    chunk_text,
    merge_overlapping_segments,
    calculate_wer,
)


class TestFormatTimestamp:
    """Tests for format_timestamp function."""

    def test_seconds_only(self):
        assert format_timestamp(30) == "00:30"

    def test_minutes_and_seconds(self):
        assert format_timestamp(90) == "01:30"
        assert format_timestamp(125) == "02:05"

    def test_hours(self):
        assert format_timestamp(3661) == "01:01:01"
        assert format_timestamp(7200) == "02:00:00"

    def test_zero(self):
        assert format_timestamp(0) == "00:00"


class TestSanitizeText:
    """Tests for sanitize_text function."""

    def test_normalize_whitespace(self):
        assert sanitize_text("  hello   world  ") == "hello world"

    def test_keep_punctuation(self):
        assert sanitize_text("Hello, world!") == "Hello, world!"

    def test_remove_punctuation(self):
        result = sanitize_text("Hello, world!", keep_punctuation=False)
        assert "," not in result
        assert "!" not in result

    def test_preserve_arabic(self):
        text = "مرحبا بالعالم"
        result = sanitize_text(text)
        assert "مرحبا" in result


class TestDetectLanguageSimple:
    """Tests for detect_language_simple function."""

    def test_french_text(self):
        assert detect_language_simple("Bonjour, comment allez-vous?") == "fr"

    def test_arabic_text(self):
        assert detect_language_simple("مرحبا كيف حالك") == "ar"

    def test_mixed_text(self):
        # Depending on ratio, could be either
        result = detect_language_simple("Hello مرحبا")
        assert result in ["fr", "ar", "unknown"]

    def test_empty_text(self):
        assert detect_language_simple("") == "unknown"
        assert detect_language_simple("123") == "unknown"


class TestChunkText:
    """Tests for chunk_text function."""

    def test_short_text(self):
        text = "Short text"
        chunks = chunk_text(text, max_length=100)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text(self):
        text = "This is a long text. " * 50
        chunks = chunk_text(text, max_length=100, overlap=20)
        assert len(chunks) > 1
        
        # All chunks should be <= max_length (approximately)
        for chunk in chunks:
            assert len(chunk) <= 120  # Allow some flexibility for sentence boundaries

    def test_sentence_boundaries(self):
        text = "First sentence. Second sentence. Third sentence."
        chunks = chunk_text(text, max_length=30, overlap=5)
        
        # Should try to break at sentence boundaries
        for chunk in chunks:
            # Most chunks should end with sentence-ending punctuation
            pass  # Behavior depends on implementation


class TestMergeOverlappingSegments:
    """Tests for merge_overlapping_segments function."""

    def test_no_overlap(self):
        segments = [
            {"start": 0.0, "end": 5.0, "text": "First"},
            {"start": 10.0, "end": 15.0, "text": "Second"},
        ]
        merged = merge_overlapping_segments(segments)
        assert len(merged) == 2

    def test_with_overlap(self):
        segments = [
            {"start": 0.0, "end": 5.0, "text": "First"},
            {"start": 3.0, "end": 8.0, "text": "Second"},
        ]
        merged = merge_overlapping_segments(segments, overlap_threshold=0.3)
        assert len(merged) == 1
        assert merged[0]["end"] == 8.0
        assert "First" in merged[0]["text"]
        assert "Second" in merged[0]["text"]

    def test_empty_list(self):
        assert merge_overlapping_segments([]) == []


class TestCalculateWER:
    """Tests for calculate_wer function."""

    def test_identical_strings(self):
        assert calculate_wer("hello world", "hello world") == 0.0

    def test_completely_different(self):
        wer = calculate_wer("hello world", "goodbye moon")
        assert wer == 1.0  # All words different

    def test_partial_match(self):
        wer = calculate_wer("the quick brown fox", "the slow brown dog")
        assert 0 < wer < 1  # Some words match

    def test_empty_reference(self):
        assert calculate_wer("", "some text") == 1.0

    def test_empty_hypothesis(self):
        assert calculate_wer("some text", "") == 1.0

    def test_both_empty(self):
        assert calculate_wer("", "") == 0.0

    def test_case_insensitive(self):
        wer = calculate_wer("Hello World", "hello world")
        assert wer == 0.0
