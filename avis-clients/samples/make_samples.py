"""Regenerate reviews_large.csv (10 000 rows) and, with --oversize, reviews_oversize.csv (> 5 MB, not committed)."""
import csv
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
TEXTS = ["Great product, works perfectly", "Terrible service, never again", "Delivered on Monday",
         "Très bon rapport qualité prix", "Produit nul, très déçu", "Colis reçu hier",
         "I love it 😍", "Not good at all", "Correct, sans plus", "Excellent support team"]
SOURCES, PRODUCTS = ["web", "store", "app", "hespress"], ["p1", "p2", "p3"]


def write(path, n, text_len=None):
    rnd = random.Random(42)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "date", "source", "product"])
        for i in range(n):
            t = rnd.choice(TEXTS) if text_len is None else ("x" * text_len)
            w.writerow([i + 1, t, f"2026-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d}",
                        rnd.choice(SOURCES), rnd.choice(PRODUCTS)])


if __name__ == "__main__":
    write(HERE / "reviews_large.csv", 10_000)
    if "--oversize" in sys.argv:
        write(HERE / "reviews_oversize.csv", 1_400, text_len=4_000)  # ~5.6 MB -> 413
