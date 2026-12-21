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


# ---------------------------------------------------------------------------------------------
# v2 (sentiment-v2 and later). normalize() above is frozen: sentiment-v1 pickles call it by name.
# Moroccan Darija is often typed in Latin letters with digits standing for Arabic sounds
# ("9lawi", "t7wa", "3jebni"). The same word is spelled many ways, so for every such token the
# canonical spelling is APPENDED (the raw token is kept), letting the model use either form.
_ARABIZI_DIGITS = {"2": "a", "3": "a", "5": "kh", "6": "t", "7": "h", "8": "gh", "9": "q"}
_TOKEN = re.compile(r"[a-z0-9']+")
_HAS_LETTER, _HAS_DIGIT = re.compile(r"[a-z]"), re.compile(r"[235-9]")
_NOT_ARABIZI = frozenset({"2nd", "3rd", "5g", "4g", "3d", "4k", "2k", "2d", "7up", "3m", "2pm", "5pm", "6pm", "7pm", "8pm", "9pm",
                          "2am", "5am", "6am", "7am", "8am", "9am", "5th", "6th", "7th", "8th", "9th"})


def arabizi_canonical(token):
    """'9lawi' -> 'qlawi', 't7wa' -> 'thwa'; None when the token is not arabizi-like."""
    if token in _NOT_ARABIZI or not (_HAS_LETTER.search(token) and _HAS_DIGIT.search(token)):
        return None
    canon = "".join(_ARABIZI_DIGITS.get(c, c) for c in token)
    return canon if canon != token else None


def normalize_v2(text):
    """normalize() + canonical spellings of arabizi tokens appended."""
    base = normalize(text)
    extra = [c for c in map(arabizi_canonical, _TOKEN.findall(base)) if c]
    return f"{base} {' '.join(extra)}" if extra else base
