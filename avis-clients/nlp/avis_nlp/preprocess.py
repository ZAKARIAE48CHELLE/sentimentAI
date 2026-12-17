"""Single source of text preprocessing (training AND serving).

Started from ../Model/darija_text.py. Sentiment cues are kept on purpose: no stop-word
removal (negations ne/pas/not/no/ma/machi survive), emojis and punctuation are kept
(char n-grams see them), elongations are capped to 2 letters instead of removed.
Extension: English "n't" is expanded to " not" so the negation is its own token.
Pickled pipelines reference avis_nlp.preprocess.normalize: keep this import path stable.
"""
import html
import re
import unicodedata

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_REPEAT = re.compile(r"(.)\1{2,}")
_SPACES = re.compile(r"\s+")
_NOT = re.compile(r"n['’]t\b")
_ARABIC_MAP = str.maketrans({
    "\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627",  # alef forms -> ا
    "\u0649": "\u064A",  # ى -> ي
    "\u06CC": "\u064A",  # Persian ی -> ي
    "\u06A9": "\u0643",  # Persian ک -> ك
    "\u0629": "\u0647",  # ة -> ه
    "\u0640": "",        # tatweel
})


def normalize(text):
    """Lowercase, strip URLs/mentions, normalize Arabic letters, cap repeated letters."""
    if text is None:
        return ""
    text = str(text)
    if text.lower() == "nan":
        return ""
    text = unicodedata.normalize("NFC", html.unescape(text))
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = text.replace("#", " ").lower()
    text = _DIACRITICS.sub("", text)
    text = text.translate(_ARABIC_MAP)
    text = _NOT.sub(" not", text)
    text = _REPEAT.sub(r"\1\1", text)  # "bzaaaaf" -> "bzaaf", "هههههه" -> "هه"
    return _SPACES.sub(" ", text).strip()
