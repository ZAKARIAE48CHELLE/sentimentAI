"""CT quality gate: the active model (or --version) must keep its level on labelled texts that live in git.
Exit code 1 when it does not. Needs no dataset download."""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import darija_seed  # noqa: E402
from avis_nlp.predictor import SentimentPredictor  # noqa: E402

THRESHOLDS = {"darija_unseen_vocab": 0.65, "darija_panel": 0.85}  # sentiment-v2 measured 0.766 and 1.0 (docs/darija_eval.json)

parser = argparse.ArgumentParser()
parser.add_argument("--version", default=None)
parser.add_argument("--models", default=str(HERE.parent / "models"))
args = parser.parse_args()
model = SentimentPredictor(Path(args.models), args.version)
sets = {"darija_unseen_vocab": pd.DataFrame(darija_seed.make_rows("heldout")),
        "darija_panel": pd.DataFrame(darija_seed.PANEL, columns=["text", "label"])}
failed = False
for name, data in sets.items():
    predicted = [p["label"] for p in model.predict(data["text"].tolist())]
    score = f1_score(data["label"], predicted, average="macro")
    ok = score >= THRESHOLDS[name]
    failed |= not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}: macro F1 {score:.3f} (minimum {THRESHOLDS[name]}, n={len(data)})")
sys.exit(1 if failed else 0)
