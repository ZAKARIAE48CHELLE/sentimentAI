"""TF-IDF + four classic classifiers. Features are fit once and shared; each model is saved as a
full sklearn Pipeline (raw text in, predict_proba out) so backend/mapper.py can load any of them."""
import time

import joblib
import mlflow
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from darija_text import normalize  # pickled by reference: keep darija_text.py next to the model
from report import ROOT, log, score

P = yaml.safe_load(open(ROOT / "params.yaml"))
C, SEED = P["classic"], P["seed"]
MODELS = ROOT / "artifacts" / "models"


def main():
    train = pd.read_csv(ROOT / "artifacts/data/train.csv", keep_default_na=False)
    test = pd.read_csv(ROOT / "artifacts/data/test.csv", keep_default_na=False)

    t0 = time.time()
    features = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, token_pattern=r"(?u)\b\w+\b",
                                 ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True,
                                 max_features=C["word_max_features"])),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5),
                                 min_df=2, max_df=0.95, sublinear_tf=True,
                                 max_features=C["char_max_features"])),
    ])
    Xtr = features.fit_transform(train["text"])
    Xte = features.transform(test["text"])
    feat_seconds = time.time() - t0
    print(f"features: {Xtr.shape} in {feat_seconds:.0f}s")

    clfs = {
        "logreg": LogisticRegression(C=C["logreg_C"], max_iter=1000, class_weight="balanced",
                                     random_state=SEED),
        # LinearSVC has no predict_proba, which mapper.py needs: calibrate it.
        "linear_svm": CalibratedClassifierCV(LinearSVC(C=C["svm_C"], class_weight="balanced",
                                                       random_state=SEED), cv=3),
        "complement_nb": ComplementNB(alpha=C["nb_alpha"]),
        "sgd": SGDClassifier(loss="modified_huber", alpha=C["sgd_alpha"], class_weight="balanced",
                             max_iter=30, random_state=SEED),
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, clf in clfs.items():
        with mlflow.start_run(run_name=name):
            t0 = time.time()
            clf.fit(Xtr, train["label"])
            seconds = feat_seconds + time.time() - t0
            m = score(test, clf.predict(Xte), seconds)
            path = MODELS / f"{name}.joblib"
            joblib.dump(Pipeline([("features", features), ("clf", clf)]), path)
            mlflow.log_params({"family": "classic", **{k: v for k, v in C.items()},
                               "train_rows": len(train), "test_rows": len(test)})
            mlflow.log_artifact(str(path), "model")
            log(name, m)


if __name__ == "__main__":
    main()
