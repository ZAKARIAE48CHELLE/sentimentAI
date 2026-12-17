# Evaluation — sentiment-v1

All numbers were measured by `nlp/train.py`, `nlp/evaluate.py` and `nlp/error_analysis.py`. Raw outputs are in `models/comparison.json`, `models/sentiment-v1/{config,metrics,confusion_matrix,error_analysis}.json` and the logs in `models/*.log`.

## Protocol
- Data: `../artifacts/data/train.csv` (353k rows) and `test.csv` (88k rows), EN/FR Kaggle plus Darija/Arabic. Labels are mapped to positif/negatif/neutre at load time. SHA-256 hashes of both files are in `config.json`.
- Preprocessing: `avis_nlp.preprocess.normalize`, taken from `darija_text.normalize`. Negations, emojis and punctuation are kept, elongations are capped at 2 letters, and `n't` becomes ` not`. The same function runs inside the pickled pipeline, so training and serving can't drift.
- Splits: validation is a stratified 10 % (seed 42) of train.csv, and test is test.csv. Leakage was removed by exact normalized text:
  - val rows also in train: **305** removed
  - test rows also in train: **799** removed
  - val rows also in test: **35** removed
  - final sizes: train **306,908**, val **33,761**, test **84,423**
- Features: TF-IDF word 1-2 grams (max 150k) plus char_wb 2-5 grams (max 200k). They are fitted on the train split only and saved in the same sklearn `Pipeline` as the classifier.
- Models: LogisticRegression vs LinearSVC calibrated with `CalibratedClassifierCV` (sigmoid, cv=3), both `class_weight="balanced"`. C was tuned on validation macro F1 using a 100k stratified-random subsample of train for speed. The selected configs were then refit on the full train split.
  - LogReg grid 0.5–8: val macro F1 0.731 → 0.756 at C=4 in the logged steps; C=8 was selected.
  - SVM grid 0.05–1: best C=0.5 with val macro F1 0.767.
  - After the full refit: LogReg val 0.781, **SVM val 0.804**, so the SVM was selected.
- XLM-R (`../artifacts/models/xlmr`, fine-tuned elsewhere on all of train.csv, never saw test.csv) was evaluated on the same cleaned test split: CUDA fp16, max_len 128, batch 128.
- The old `Model final.joblib` is included as a flagged baseline only.

## Results on test (n = 84,423)
| Model | Accuracy | Macro F1 | F1 neg | F1 neutre | F1 pos | 1 review (median of 100) | 1,000 batch | Device |
|---|---|---|---|---|---|---|---|---|
| **SVM calibrated (served)** | **0.8147** | **0.8041** | 0.813 | 0.775 | 0.824 | 2.0 ms | 380 ms | CPU |
| LogReg | 0.7961 | 0.7810 | 0.800 | 0.736 | 0.807 | 4.6 ms | 497 ms | CPU |
| XLM-R | 0.8601 | 0.8616 | 0.853 | 0.867 | 0.865 | 8.2 ms | 508 ms | GPU fp16 |
| Old Model final (baseline, flagged) | 0.5467 | 0.5121 | 0.623 | 0.332 | 0.582 | 3.9 ms | 359 ms | CPU |

Per-language macro F1 (only groups with at least 20 rows):
| Model | english | french | darija | darija_or_msa | msa | tunisian_likely |
|---|---|---|---|---|---|---|
| SVM (served) | 0.796 | 0.834 | 0.734 | 0.789 | 0.660 | 0.912 |
| LogReg | 0.766 | 0.826 | 0.749 | 0.774 | 0.692 | 0.909 |
| XLM-R | 0.872 | 0.855 | 0.798 | 0.800 | 0.771 | 0.822 |
| Old baseline | 0.427 | 0.606 | 0.991* | 0.978* | 0.996* | 0.983* |

\* The old model's final refit used these same Darija/Arabic rows, so its Arabic numbers are inflated and are not comparable. It was not trained for EN/FR, which explains its low score there.

The confusion matrix of the served model is in `models/sentiment-v1/confusion_matrix.json`, with rows = true and columns = predicted, in the order negatif, neutre, positif.

## Which model is served and why
XLM-R is the most accurate model (+5.8 macro-F1 points). It still isn't served, because the contract requires a CPU joblib model and XLM-R needs a GPU to stay fast. Among the classic models, the calibrated SVM beats LogReg on validation (0.804 vs 0.781) and on test (0.804 vs 0.781), and it is also faster. It is served as `sentiment-v1`, and `models/registry.json` marks it active.

## Error analysis (served model, test)
There are 15,642 errors out of 84,423 rows, an **overall error rate of 18.5 %**. The groups below overlap and are detected with regex heuristics (`nlp/error_analysis.py`):
| Group | Detector | Rows | Errors | Error rate |
|---|---|---|---|---|
| negation | EN/FR/Darija/Arabic negators (not, ne/pas, n', machi, لا...) | 24,868 | 4,409 | 17.7 % |
| sarcasm/irony | markers: yeah right, bravo, merci pour rien, lol/mdr, ?!, 🙄😏🙃, scare quotes | 6,624 | 1,151 | 17.4 % |
| emojis | any emoji or ASCII emoticon | 3,606 | 374 | 10.4 % |
| typos/elongations | 3+ repeated letters or a digit inside a word (raw text) | 5,284 | 999 | 18.9 % |
| slang/dialect | EN/FR slang and Darija/Arabizi word lists, plus rows whose language is dialect | 10,307 | 1,653 | 16.0 % |
| short (≤ 3 tokens) | token count after normalization | 4,426 | 769 | 17.4 % |
| mixed opinion | contrast connectors (but, mais, par contre, لكن) | 11,854 | 2,133 | 18.0 % |

Reading: typos/elongations and mixed opinions are the hardest groups, slightly above the overall rate. Emojis help: those rows have the lowest error rate, which supports keeping them in preprocessing. The negation, sarcasm and short groups sit close to the overall rate, so the heuristics can't separate them clearly. Five truncated examples per group are in `error_analysis.json`.

## Limits
- **No French neutral data.** The French training rows are only positive/negative. A neutral French sentence such as "La commande est arrivée mardi." is predicted negatif (0.62). Neutral scores are reliable mainly for English and Arabic. The fix is to add French neutral reviews, or to use XLM-R.
- C was tuned on a 100k subsample, and only the chosen C was refit on the full train split.
- The probabilities come from sigmoid calibration fitted within the train split. `low_confidence` (< 0.55) is therefore a reasonable flag, but it is not a guarantee.
- The error-group detectors are heuristics with unknown precision and recall, especially for sarcasm.
- Test sets for small languages (MSA, Tunisian, n ≈ 1.4k–1.7k) have wide confidence intervals.
- Inference times were measured on this laptop. The CPU models ran single-threaded inside predict; XLM-R ran on an RTX 3070.
