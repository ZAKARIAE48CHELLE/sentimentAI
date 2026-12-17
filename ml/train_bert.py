"""Fine-tune a multilingual BERT-family model (default XLM-RoBERTa base) on the same split."""
import time

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from report import ROOT, log, score

P = yaml.safe_load(open(ROOT / "params.yaml"))
B, SEED = P["bert"], P["seed"]
LABELS = ["negative", "neutral", "positive"]
OUT = ROOT / "artifacts" / "models" / "xlmr"


def batches(texts, size):
    for i in range(0, len(texts), size):
        yield texts[i:i + size]


def main():
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train = pd.read_csv(ROOT / "artifacts/data/train.csv", keep_default_na=False)
    test = pd.read_csv(ROOT / "artifacts/data/test.csv", keep_default_na=False)
    if B["train_rows"]:
        train = train.sample(min(B["train_rows"], len(train)), random_state=SEED)
    y = train["label"].map(LABELS.index).to_numpy()

    tok = AutoTokenizer.from_pretrained(B["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        B["model_name"], num_labels=3, id2label=dict(enumerate(LABELS)),
        label2id={l: i for i, l in enumerate(LABELS)}).to(dev)
    enc = lambda t: tok(list(t), truncation=True, max_length=B["max_len"], padding=True,
                        return_tensors="pt").to(dev)

    # Same idea as class_weight="balanced" in the classic models: neutral is the minority class.
    counts = np.bincount(y, minlength=3)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(y) / (3 * counts), dtype=torch.float, device=dev))
    steps = B["epochs"] * int(np.ceil(len(train) / B["batch_size"]))
    opt = torch.optim.AdamW(model.parameters(), lr=B["lr"], weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    with mlflow.start_run(run_name="xlmr"):
        mlflow.log_params({"family": "transformer", **B, "train_rows_used": len(train),
                           "test_rows": len(test), "device": dev})
        t0, step = time.time(), 0
        model.train()
        for epoch in range(B["epochs"]):
            order = np.random.default_rng(SEED + epoch).permutation(len(train))
            texts, labels = train["text"].to_numpy()[order], y[order]
            for i in range(0, len(texts), B["batch_size"]):
                with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                    logits = model(**enc(texts[i:i + B["batch_size"]])).logits
                    loss = loss_fn(logits.float(), torch.tensor(labels[i:i + B["batch_size"]], device=dev))
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1
                if step % 500 == 0:
                    mlflow.log_metric("train_loss", loss.item(), step=step)
                    print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        seconds = time.time() - t0

        model.eval()
        preds = []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            for chunk in batches(test["text"].tolist(), 128):
                preds += model(**enc(chunk)).logits.argmax(-1).tolist()
        log("xlmr", score(test, np.array(LABELS)[preds], seconds))

        # ~1 GB of weights: versioned by DVC (artifacts/models/xlmr), not copied into MLflow.
        OUT.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(OUT)
        tok.save_pretrained(OUT)
        mlflow.log_param("model_dir", str(OUT))


if __name__ == "__main__":
    main()
