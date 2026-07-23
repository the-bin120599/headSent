
from __future__ import annotations

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def ensure_nltk() -> None:
    for resource in ("stopwords", "punkt", "punkt_tab", "wordnet", "vader_lexicon"):
        nltk.download(resource, quiet=True)


_LEMMATIZER = WordNetLemmatizer()
_NON_ALNUM = re.compile(r"[^a-zA-Z0-9\s]")


def clean_text(text: str) -> str:
    """Lower-case, strip punctuation, tokenise, lemmatise, drop stop-words."""
    if not isinstance(text, str):
        return ""
    text = _NON_ALNUM.sub("", text.lower())
    tokens = word_tokenize(text)
    stop = set(stopwords.words("english"))
    return " ".join(_LEMMATIZER.lemmatize(t) for t in tokens if t not in stop)
