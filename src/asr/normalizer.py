"""Text normalization utilities for ASR output."""
from __future__ import annotations

import re
from typing import Optional


class TextNormalizer:
    """Text normalization for transcription output."""

    # French number words
    FRENCH_NUMBERS = {
        "zéro": "0", "un": "1", "deux": "2", "trois": "3", "quatre": "4",
        "cinq": "5", "six": "6", "sept": "7", "huit": "8", "neuf": "9",
        "dix": "10", "onze": "11", "douze": "12", "treize": "13", "quatorze": "14",
        "quinze": "15", "seize": "16", "vingt": "20", "trente": "30",
        "quarante": "40", "cinquante": "50", "soixante": "60",
        "cent": "100", "mille": "1000", "million": "1000000",
    }

    # Arabic-French transliteration (basic)
    ARABIC_TRANSLITERATION = {
        "ا": "a", "ب": "b", "ت": "t", "ث": "th", "ج": "j", "ح": "h",
        "خ": "kh", "د": "d", "ذ": "dh", "ر": "r", "ز": "z", "س": "s",
        "ش": "sh", "ص": "s", "ض": "d", "ط": "t", "ظ": "z", "ع": "'",
        "غ": "gh", "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m",
        "ن": "n", "ه": "h", "و": "w", "ي": "y", "ء": "'",
    }

    def __init__(self, language: str = "fr"):
        """Initialize normalizer for specific language."""
        self.language = language

    def normalize(
        self,
        text: str,
        normalize_numbers: bool = True,
        normalize_dates: bool = True,
        normalize_times: bool = True,
        transliterate: bool = False,
    ) -> str:
        """
        Apply all normalizations to text.

        Args:
            text: Input text
            normalize_numbers: Convert number words to digits
            normalize_dates: Normalize date formats
            normalize_times: Normalize time formats
            transliterate: Transliterate Arabic to Latin

        Returns:
            Normalized text
        """
        if normalize_numbers:
            text = self.normalize_numbers(text)

        if normalize_dates:
            text = self.normalize_dates(text)

        if normalize_times:
            text = self.normalize_times(text)

        if transliterate:
            text = self.transliterate_arabic(text)

        # General cleanup
        text = self.cleanup(text)

        return text

    def normalize_numbers(self, text: str) -> str:
        """Convert number words to digits."""
        if self.language == "fr":
            # Sort by length to match longer words first
            for word, digit in sorted(
                self.FRENCH_NUMBERS.items(),
                key=lambda x: len(x[0]),
                reverse=True,
            ):
                pattern = rf"\b{word}\b"
                text = re.sub(pattern, digit, text, flags=re.IGNORECASE)

        return text

    def normalize_dates(self, text: str) -> str:
        """Normalize date expressions."""
        # French date patterns
        patterns = [
            # "le 15 janvier 2024" -> "15/01/2024"
            (
                r"le\s+(\d{1,2})\s+(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)\s+(\d{4})",
                self._format_french_date,
            ),
            # "15 janvier" -> "15/01"
            (
                r"(\d{1,2})\s+(janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)",
                self._format_french_date_short,
            ),
        ]

        for pattern, replacer in patterns:
            text = re.sub(pattern, replacer, text, flags=re.IGNORECASE)

        return text

    def _format_french_date(self, match: re.Match) -> str:
        """Format full French date."""
        day = match.group(1).zfill(2)
        month = self._french_month_to_number(match.group(2))
        year = match.group(3)
        return f"{day}/{month}/{year}"

    def _format_french_date_short(self, match: re.Match) -> str:
        """Format short French date."""
        day = match.group(1).zfill(2)
        month = self._french_month_to_number(match.group(2))
        return f"{day}/{month}"

    def _french_month_to_number(self, month: str) -> str:
        """Convert French month name to number."""
        months = {
            "janvier": "01", "février": "02", "mars": "03", "avril": "04",
            "mai": "05", "juin": "06", "juillet": "07", "août": "08",
            "septembre": "09", "octobre": "10", "novembre": "11", "décembre": "12",
        }
        return months.get(month.lower(), "00")

    def normalize_times(self, text: str) -> str:
        """Normalize time expressions."""
        # "quinze heures trente" -> "15h30"
        pattern = r"(\d{1,2})\s*heures?\s*(?:(\d{1,2})\s*(?:minutes?)?)?"
        text = re.sub(
            pattern,
            lambda m: f"{m.group(1)}h{m.group(2) or '00'}",
            text,
            flags=re.IGNORECASE,
        )

        return text

    def transliterate_arabic(self, text: str) -> str:
        """Transliterate Arabic text to Latin characters."""
        result = []
        for char in text:
            if char in self.ARABIC_TRANSLITERATION:
                result.append(self.ARABIC_TRANSLITERATION[char])
            else:
                result.append(char)
        return "".join(result)

    def cleanup(self, text: str) -> str:
        """General text cleanup."""
        # Normalize whitespace
        text = " ".join(text.split())

        # Fix punctuation spacing
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        text = re.sub(r"([.,!?;:])\s*", r"\1 ", text)

        # Remove duplicate punctuation
        text = re.sub(r"([.,!?;:])\1+", r"\1", text)

        return text.strip()
