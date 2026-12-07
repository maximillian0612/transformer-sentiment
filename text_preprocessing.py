"""
text_preprocessing.py
----------------------
Shared text cleaning, imported by BOTH train.py and app.py -- same
training/serving-skew prevention pattern used in every prior NLP project
in this portfolio (Project 4's text_preprocessing.py).
"""

import re

_HTML_TAG_PATTERN = re.compile(r"<br\s*/?>|<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Strips HTML tags and collapses whitespace. Lowercasing/punctuation
    handling is left to TextVectorization downstream, not duplicated here."""
    text = _HTML_TAG_PATTERN.sub(" ", text)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()
    return text
