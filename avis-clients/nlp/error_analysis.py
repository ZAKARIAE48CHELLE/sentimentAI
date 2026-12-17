"""Group the served model's test errors by phenomenon (heuristic, regex detectors)."""
import json
import re
import sys

from common import MODELS, load_splits

sys.path.insert(0, str(MODELS.parent / "nlp"))
from avis_nlp.predictor import SentimentPredictor  # noqa: E402

E = re.compile("[\U0001F300-\U0001FAFF☀-➿\U0001F1E6-\U0001F1FF]|[:;]-?[)(DPp]")
DETECTORS = {  # name -> (regex on the normalized text, description)
    "negation": (r"\b(not|no|never|nothing|nobody|ne|pas|jamais|rien|aucun|aucune|sans|ma|machi|mashi|walo|ماشي|ما|لا|ليس|مش|ميش)\b|n'|\bmach?\w*ch\b",
                 "negation words EN/FR/Darija/Arabic (ne/pas, n', not, ma...ch, machi, لا)"),
    "sarcasm_irony": (r"\b(yeah right|sure|great job|bravo|merci pour rien|thanks a lot|as if|lol|mdr|ptdr|bien sûr|évidemment|wow)\b|\?!|!\?|🙄|😏|🙃|\"[^\"]+\"",
                      "irony markers (yeah right, bravo, merci pour rien, lol/mdr, ?!, 🙄😏🙃, scare quotes)"),
    "emojis": (None, "any emoji or ASCII emoticon"),
    "typos_elongations": (r"(\w)\1\1|(\w)\2(?=\b)\w*|\b\w*[a-z]\d[a-z]\w*\b",
                          "on RAW text: a letter repeated 3+ times, or digit-in-word (Arabizi-like/typos)"),
    "slang_dialect": (r"\b(lol|mdr|ptdr|omg|wtf|idk|tbh|kiffe?|grave|ouf|chelou|nul|bzaf|bzzaf|zwin|mzyan|khayb|wakha|safi|daba|bghit|wesh|wallah|3la|ghir)\b",
                      "slang list EN/FR + Darija/Arabizi words; plus every row whose language is darija/arabizi/tunisian"),
    "short_le3_tokens": (None, "<= 3 whitespace tokens"),
    "mixed_opinion": (r"\b(but|however|although|mais|cependant|pourtant|par contre|sauf|walakin|ولكن|لكن|بصح)\b",
                      "contrast connectors (but/mais/par contre/لكن)"),
}
DIALECTS = {"darija", "darija_or_msa", "maghrebi_arabizi", "tunisian_likely"}


def flags(raw, norm, lang):
    out = {}
    for name, (rx, _) in DETECTORS.items():
        if name == "emojis":
            out[name] = bool(E.search(raw))
        elif name == "short_le3_tokens":
            out[name] = len(norm.split()) <= 3
        elif name == "typos_elongations":
            out[name] = bool(re.search(r"([a-zA-Z؀-ۿ])\1\1|\b[a-z]+\d[a-z]+\b", raw.lower()))
        else:
            out[name] = bool(re.search(rx, norm)) or (name == "slang_dialect" and lang in DIALECTS)
    return out


if __name__ == "__main__":
    assert flags("Not good 😡", "not good 😡", "english")["negation"] and flags("ok", "ok", "english")["short_le3_tokens"]
    _, _, test, _, _ = load_splits()
    pred = SentimentPredictor(MODELS)
    labels = [r["label"] for r in (pred.predict(test["text"].tolist()[i:i + 5000]) for i in range(0, len(test), 5000)) for r in r]
    test["pred"] = labels
    test["err"] = test["pred"] != test["label"]
    F = [flags(r, n, l) for r, n, l in zip(test["text"], test["norm"], test["language"])]
    overall = float(test["err"].mean())
    groups = {}
    for name, (_, desc) in DETECTORS.items():
        m = [f[name] for f in F]
        sub = test[m]
        errs = sub[sub["err"]]
        groups[name] = {"detector": desc, "n_test_rows": int(len(sub)), "n_errors": int(len(errs)),
                        "error_rate": round(float(sub["err"].mean()), 4) if len(sub) else None,
                        "share_of_all_errors": round(len(errs) / max(1, int(test["err"].sum())), 4),
                        "examples": [{"text": t[:200], "true": a, "pred": b, "language": lg}
                                     for t, a, b, lg in errs[["text", "label", "pred", "language"]].sample(min(5, len(errs)), random_state=0).itertuples(index=False)]}
    out = {"model_version": pred.version, "n_test": len(test), "n_errors": int(test["err"].sum()),
           "overall_error_rate": round(overall, 4), "groups": groups,
           "limits": "Regex heuristics: groups overlap, sarcasm detector has low recall/precision, typo detector misses non-elongation typos, dialect group partly defined by the dataset language column."}
    (MODELS / "sentiment-v1" / "error_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, g in groups.items():
        print(f"{k:20s} rows={g['n_test_rows']:6d} errors={g['n_errors']:5d} rate={g['error_rate']}")
    print("overall", round(overall, 4))
