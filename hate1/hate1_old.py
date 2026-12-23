"""Hate speech classification (hate1): Normal (0), Offensive (1), Hate (2).

Usage:
    python hate1.py cv      <train_root>                         # compare models with 5-fold CV
    python hate1.py predict <train_root> <test_root> <out_file>  # train on all data, predict test

<train_root> is the folder containing hate1-train.labels and data/hate1/train/.
<test_root> is the folder containing data/hate1/test/.
"""
import csv
import os
import sys

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.model_selection import cross_validate as sk_cross_validate
from sklearn.pipeline import make_pipeline, make_union

SEED = 42
CLASS_NAMES = ["Normal", "Offensive", "Hate"]


def read_labels(root):
    ids, labels = [], []
    with open(os.path.join(root, "hate1-train.labels"), encoding="utf-8") as f:
        for line in f:
            tid, label = line.strip().rsplit(";", 1)
            ids.append(tid)
            labels.append(int(label))
    return ids, np.array(labels)


def read_texts(root, ids):
    texts = []
    for tid in ids:
        with open(os.path.join(root, tid), encoding="utf-8", errors="replace") as f:
            texts.append(f.read())
    return texts


def read_bow_features(root, ids, n_features=5000):
    """Load the provided sparse bag-of-words features, aligned to `ids`."""
    rows = {}
    with open(os.path.join(root, "hate1-train.features"), encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            rows[parts[0]] = [tuple(map(int, p.split(":"))) for p in parts[1:]]
    data, indices, indptr = [], [], [0]
    for tid in ids:
        for idx, count in rows.get(tid, []):
            indices.append(idx)
            data.append(count)
        indptr.append(len(indices))
    return csr_matrix((data, indices, indptr), shape=(len(ids), n_features), dtype=float)


class ShiftedLogReg(LogisticRegression):
    """Logistic regression that boosts the rare Hate class before taking the argmax.

    class_weight="balanced" alone still under-predicts Hate (2.4% of the data); adding
    `hate_shift` to its log-probability raised CV balanced accuracy from ~0.71 to ~0.78.
    """

    def __init__(self, hate_shift=1.5, C=1.0, class_weight="balanced", max_iter=3000):
        super().__init__(C=C, class_weight=class_weight, max_iter=max_iter)
        self.hate_shift = hate_shift

    def predict(self, X):
        log_proba = self.predict_log_proba(X)
        log_proba[:, list(self.classes_).index(2)] += self.hate_shift
        return self.classes_[log_proba.argmax(axis=1)]


def text_model(clf):
    features = make_union(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=100000,
                        sublinear_tf=True),
        TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                        max_features=200000, sublinear_tf=True, dtype=np.float32),
    )
    return make_pipeline(features, clf)


def models():
    return {
        "tfidf+logreg": text_model(LogisticRegression(C=1, class_weight="balanced",
                                                      max_iter=3000)),
        "tfidf+logreg+hate_shift": text_model(ShiftedLogReg(hate_shift=1.5, C=1)),
    }


def cross_validate(root):
    ids, y = read_labels(root)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    X_bow = read_bow_features(root, ids)
    baseline = LogisticRegression(class_weight="balanced", max_iter=3000)
    scores = cross_val_score(baseline, X_bow, y, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
    print(f"{'bow+logreg (provided features)':32s} BACC = {scores.mean():.4f} +/- {scores.std():.4f}")

    texts = read_texts(root, ids)
    for name, model in models().items():
        # n_jobs=1: char n-grams are memory hungry, parallel folds run out of RAM
        scores = cross_val_score(model, texts, y, cv=cv, scoring="balanced_accuracy", n_jobs=1)
        print(f"{name:32s} BACC = {scores.mean():.4f} +/- {scores.std():.4f}")


def accuracy_metrics(model, texts, y):
    """(accuracy, BACC) on the training data itself, and the 5-fold CV estimate of both."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print("Estimating test accuracy with 5-fold CV ...", flush=True)
    # error_score="raise": a fold that fails (e.g. out of memory) must not silently become NaN
    cv_res = sk_cross_validate(clone(model), texts, y, cv=cv, n_jobs=1, error_score="raise",
                               scoring=["accuracy", "balanced_accuracy"])
    # same folds as sk_cross_validate used (fixed random_state), to describe each split
    folds = [(f"fold {k + 1}", len(tr), len(te), cv_res["test_accuracy"][k],
              cv_res["test_balanced_accuracy"][k], class_counts(y[te]))
             for k, (tr, te) in enumerate(cv.split(texts, y))]
    train_pred = model.predict(texts)
    return {"train": (accuracy_score(y, train_pred), balanced_accuracy_score(y, train_pred)),
            "cv": (cv_res["test_accuracy"].mean(), cv_res["test_balanced_accuracy"].mean()),
            "folds": folds}


def class_counts(labels):
    return " | ".join(f"{name} {n} ({100 * n / len(labels):.1f}%)" for name, n in
                      zip(CLASS_NAMES, np.bincount(labels, minlength=len(CLASS_NAMES))))


def write_readable(out_file, test_ids, preds, test_texts, metrics, y):
    """Human-readable copy (not for submission): accuracy summary on top, a blank line,
    then one row per test tweet with its label, class name and full text."""
    rows = [["metric", "accuracy", "balanced accuracy", "note"],
            ["train", f"{metrics['train'][0]:.4f}", f"{metrics['train'][1]:.4f}",
             "model scored on the tweets it was trained on (optimistic)"],
            ["test (estimate)", f"{metrics['cv'][0]:.4f}", f"{metrics['cv'][1]:.4f}",
             "5-fold cross-validation on the training data: expected score on the test set"],
            ["test (real)", "?", "?", "unknown until grading: the test labels are hidden"],
            [],
            ["tweet_id", "label", "class", "text"]]
    rows += [[os.path.basename(tid), int(p), CLASS_NAMES[p], " ".join(text.split())]
             for tid, p, text in zip(test_ids, preds, test_texts)]

    path = os.path.splitext(out_file)[0] + "_readable.csv"
    # utf-8-sig so Excel shows emojis and accented letters correctly
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"Wrote readable version to {path}")


def predict(train_root, test_root, out_file, model_name="tfidf+logreg+hate_shift"):
    ids, y = read_labels(train_root)
    texts = read_texts(train_root, ids)
    model = models()[model_name]
    model.fit(texts, y)
    metrics = accuracy_metrics(model, texts, y)

    test_dir = os.path.join("data", "hate1", "test")
    test_ids = sorted(f"{test_dir}/{name}".replace(os.sep, "/")
                      for name in os.listdir(os.path.join(test_root, test_dir))
                      if name.endswith(".txt"))
    test_texts = read_texts(test_root, test_ids)
    preds = model.predict(test_texts)
    with open(out_file, "w", encoding="utf-8", newline="\n") as f:
        for tid, p in zip(test_ids, preds):
            f.write(f"{tid};{p}\n")
    print(f"Wrote {len(test_ids)} predictions to {out_file} "
          f"(class counts: {np.bincount(preds, minlength=3).tolist()})")

    write_readable(out_file, test_ids, preds, test_texts, metrics, y)
    print(f"Train:           accuracy {metrics['train'][0]:.4f}, BACC {metrics['train'][1]:.4f}")
    print(f"Test (CV est.):  accuracy {metrics['cv'][0]:.4f}, BACC {metrics['cv'][1]:.4f}")
    for label, name in enumerate(CLASS_NAMES):
        print(f"  {label} {name:10s} {np.sum(preds == label):5d} tweets")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "cv":
        cross_validate(sys.argv[2])
    elif len(sys.argv) == 5 and sys.argv[1] == "predict":
        predict(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print(__doc__)
        sys.exit(1)
