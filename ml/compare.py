"""Rank every model by overall macro F1 and write the comparison table."""
import json

import pandas as pd

from report import METRICS

rows = []
for f in sorted(METRICS.glob("*.json")):
    if f.stem == "best":
        continue
    m = json.loads(f.read_text())
    d = m["by_language"].get("darija", {})
    rows.append({"model": f.stem, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                 **{f"{l}_macro_f1": m["by_language"].get(l, {}).get("macro_f1")
                    for l in ("english", "french", "darija", "msa")},
                 "darija_accuracy": d.get("accuracy"), "train_seconds": m["train_seconds"]})
table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
(METRICS / "comparison.md").write_text(table.to_markdown(index=False))
best = table.iloc[0]
(METRICS / "best.json").write_text(json.dumps({"model": best["model"], "macro_f1": best["macro_f1"],
                                               "accuracy": best["accuracy"]}, indent=2))
print(table.to_string(index=False))
print("best:", best["model"])
