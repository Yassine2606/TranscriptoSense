"""Utility functions for TranscriptoSense."""
from __future__ import annotations

import re
import unicodedata
from typing import Any


def format_timestamp(seconds: float) -> str:
    """
    Format seconds as HH:MM:SS or MM:SS.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def sanitize_text(text: str, keep_punctuation: bool = True) -> str:
    """
    Sanitize text by normalizing unicode and removing unwanted characters.

    Args:
        text: Input text
        keep_punctuation: Whether to keep punctuation

    Returns:
        Sanitized text
    """
    # Normalize unicode
    text = unicodedata.normalize("NFKC", text)

    # Remove control characters
    text = "".join(char for char in text if not unicodedata.category(char).startswith("C"))

    # Normalize whitespace
    text = " ".join(text.split())

    if not keep_punctuation:
        # Keep Arabic characters
        text = re.sub(r"[^\w\s\u0600-\u06FF]", "", text)

    return text.strip()


def detect_language_simple(text: str) -> str:
    """
    Simple language detection based on character ranges.

    Args:
        text: Input text

    Returns:
        Language code (fr, ar, unknown)
    """
    arabic_count = sum(1 for char in text if "\u0600" <= char <= "\u06FF")
    latin_count = sum(1 for char in text if char.isascii() and char.isalpha())

    total = arabic_count + latin_count
    if total == 0:
        return "unknown"

    if arabic_count / total > 0.5:
        return "ar"
    elif latin_count / total > 0.5:
        return "fr"

    return "unknown"


def chunk_text(text: str, max_length: int = 512, overlap: int = 50) -> list[str]:
    """
    Split text into chunks for processing by models with length limits.

    Args:
        text: Input text
        max_length: Maximum chunk length
        overlap: Overlap between chunks

    Returns:
        List of text chunks
    """
    if len(text) <= max_length:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + max_length

        # Try to break at sentence boundary
        if end < len(text):
            # Look for sentence end
            for sep in [". ", "! ", "? ", "\n"]:
                last_sep = text.rfind(sep, start, end)
                if last_sep > start:
                    end = last_sep + 1
                    break

        chunks.append(text[start:end].strip())
        start = end - overlap

    return chunks


def merge_overlapping_segments(
    segments: list[dict[str, Any]],
    overlap_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """
    Merge segments that overlap significantly.

    Args:
        segments: List of segments with start/end times
        overlap_threshold: Minimum overlap ratio to merge

    Returns:
        Merged segments
    """
    if not segments:
        return []

    # Sort by start time
    sorted_segments = sorted(segments, key=lambda x: x.get("start", 0))
    merged = [sorted_segments[0].copy()]

    for seg in sorted_segments[1:]:
        last = merged[-1]
        last_end = last.get("end", 0)
        seg_start = seg.get("start", 0)
        seg_end = seg.get("end", 0)

        # Check overlap
        if seg_start < last_end:
            overlap = last_end - seg_start
            seg_duration = seg_end - seg_start

            if seg_duration > 0 and overlap / seg_duration >= overlap_threshold:
                # Merge
                last["end"] = max(last_end, seg_end)
                last["text"] = last.get("text", "") + " " + seg.get("text", "")
            else:
                merged.append(seg.copy())
        else:
            merged.append(seg.copy())

    return merged


def calculate_wer(reference: str, hypothesis: str) -> float:
    """
    Calculate Word Error Rate between reference and hypothesis.

    Args:
        reference: Reference transcription
        hypothesis: Hypothesis transcription

    Returns:
        WER as a float (0.0 to 1.0+)
    """
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()

    if not ref_words:
        return 1.0 if hyp_words else 0.0

    # Build distance matrix
    d = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]

    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(hyp_words) + 1):
        d[0][j] = j

    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])

    return d[len(ref_words)][len(hyp_words)] / len(ref_words)
