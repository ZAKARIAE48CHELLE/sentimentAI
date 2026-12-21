"""Arabic script -> arabizi (Latin letters + digits) transliteration, TRAINING-TIME ONLY.

There is almost no labelled Latin-script Darija (37 of 57,713 rows in the Moroccan dataset) but plenty in Arabic
script. Transliterating the labelled Arabic-script rows keeps their labels and teaches the character n-grams of the
way Moroccans type: 3=ع 7=ح 9=ق 5=خ, 'ch'=ش, vowels optional. Spelling is deliberately randomised because arabizi
has no standard: the same word comes out as "zwin", "zwine", "zouin"...
"""
import random
import re

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ARABIC = re.compile(r"[\u0600-\u06FF]")

# letter -> [(variant, weight)]
MAP = {
    "ا": [("a", 1)], "أ": [("a", 1)], "إ": [("i", 0.5), ("a", 0.5)], "آ": [("a", 1)], "ٱ": [("a", 1)],
    "ب": [("b", 1)], "ت": [("t", 1)], "ث": [("t", 0.7), ("th", 0.3)], "ج": [("j", 0.85), ("g", 0.15)],
    "ح": [("7", 0.75), ("h", 0.25)], "خ": [("kh", 0.55), ("5", 0.35), ("7'", 0.1)], "د": [("d", 1)],
    "ذ": [("d", 0.6), ("dh", 0.2), ("z", 0.2)], "ر": [("r", 1)], "ز": [("z", 1)], "س": [("s", 1)],
    "ش": [("ch", 0.7), ("sh", 0.3)], "ص": [("s", 0.7), ("9", 0.15), ("ss", 0.15)], "ض": [("d", 0.7), ("dh", 0.15), ("9", 0.15)],
    "ط": [("t", 0.6), ("6", 0.4)], "ظ": [("d", 0.4), ("z", 0.3), ("6", 0.3)], "ع": [("3", 0.7), ("a", 0.2), ("aa", 0.1)],
    "غ": [("gh", 0.6), ("8", 0.15), ("r", 0.25)], "ف": [("f", 1)], "ق": [("9", 0.6), ("q", 0.3), ("k", 0.1)],
    "ك": [("k", 1)], "ل": [("l", 1)], "م": [("m", 1)], "ن": [("n", 1)], "ه": [("h", 0.7), ("a", 0.3)],
    "و": [("w", 0.45), ("o", 0.25), ("ou", 0.3)], "ي": [("i", 0.45), ("y", 0.35), ("ee", 0.2)],
    "ى": [("a", 0.6), ("i", 0.4)], "ة": [("a", 0.6), ("h", 0.25), ("", 0.15)], "ء": [("2", 0.5), ("", 0.5)],
    "ئ": [("2", 0.4), ("y", 0.3), ("i", 0.3)], "ؤ": [("2", 0.4), ("o", 0.3), ("w", 0.3)],
    "گ": [("g", 1)], "ڤ": [("v", 1)], "پ": [("p", 1)], "چ": [("ch", 1)], "ک": [("k", 1)], "ی": [("i", 0.6), ("y", 0.4)],
    "،": [(",", 1)], "؟": [("?", 1)], "؛": [(";", 1)],
}
VOWELS = set("aeiouy")


def _pick(rng, options):
    r, acc = rng.random() * sum(w for _, w in options), 0.0
    for v, w in options:
        acc += w
        if r <= acc:
            return v
    return options[-1][0]


def _word(word, rng):
    word = _DIACRITICS.sub("", word)
    out = []
    if word.startswith("ال") and len(word) > 3:  # definite article: "lktab"
        out.append("l")
        word = word[2:]
    for ch in word:
        piece = _pick(rng, MAP[ch]) if ch in MAP else ch
        # arabizi writers often add a short vowel between two consonants that Arabic script leaves out
        if out and piece and out[-1] and out[-1][-1] not in VOWELS and piece[0] not in VOWELS and piece[0].isalpha() \
                and out[-1][-1].isalpha() and rng.random() < 0.3:
            out.append(rng.choice("ea"))
        out.append(piece)
    return "".join(out)


def to_arabizi(text, rng):
    """Transliterate the Arabic-script words of `text`; everything else (Latin words, digits, emojis) is kept."""
    return re.sub(r"[\u0600-\u06FF]+", lambda m: _word(m.group(0), rng), str(text))


def is_arabic(text):
    return bool(_ARABIC.search(str(text)))


if __name__ == "__main__":
    rng = random.Random(1)
    for s in ["مشي زوين بزاف", "خدمة خايبة وغالية", "عجبني بزاف الله يبارك فيك", "الخدمة نقية والتوصيل سريع"]:
        print(s, "->", [to_arabizi(s, rng) for _ in range(3)])
