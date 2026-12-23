"""Hate speech knows no borders (hate3): topic of Turkish tweets.

Labels: Religion (0), Gender (1), Race (2), Politics (3), Sports (4).

Usage:
    python hate3.py cv      <train_root>                         # 5-fold CV balanced accuracy
    python hate3.py predict <train_root> <test_root> <out_file>  # train on all, predict test

<train_root> is the folder containing the *.labels file and data/hate3/train/.
<test_root> is the folder containing data/hate3/test/.

Model: language-independent word (1-2) + character (2-5) TF-IDF n-grams with a linear SVM.
Character n-grams suit Turkish well: it glues suffixes onto word stems
("müslüman", "müslümanlar", "müslümanların"), so whole words rarely repeat but their
pieces do. Turkish-specific cleaning (I/ı lowercasing, replacing links and @mentions)
was tried and scored slightly worse in CV, so plain lowercasing is used.
"""
import csv
import glob
import os
import sys

import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.model_selection import cross_validate as sk_cross_validate
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

SEED = 42
CLASS_NAMES = ["Religion", "Gender", "Race", "Politics", "Sports"]


def read_labels(root):
    label_files = glob.glob(os.path.join(root, "*.labels"))
    if len(label_files) != 1:
        sys.exit(f"Expected exactly one *.labels file in {root}, found {label_files}")
    ids, labels = [], []
    with open(label_files[0], encoding="utf-8") as f:
        for line in f:
            if line.strip():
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


def make_model():
    features = make_union(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=200000,
                        sublinear_tf=True),
        TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                        max_features=300000, sublinear_tf=True, dtype=np.float32),
    )
    # LinearSVC instead of logistic regression: same accuracy class, far less memory
    # (logistic regression ran out of RAM on 48k tweets x 500k features)
    return make_pipeline(features, LinearSVC(C=1, class_weight="balanced"))


def cross_validate(root):
    ids, y = read_labels(root)
    print(f"{len(y)} tweets, class counts: {np.bincount(y, minlength=5).tolist()}")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # n_jobs=1: character n-grams are memory hungry, parallel folds can run out of RAM
    scores = cross_val_score(make_model(), read_texts(root, ids), y, cv=cv,
                             scoring="balanced_accuracy", n_jobs=1)
    print(f"BACC = {scores.mean():.4f} +/- {scores.std():.4f}")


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


def predict(train_root, test_root, out_file):
    ids, y = read_labels(train_root)
    texts = read_texts(train_root, ids)
    model = make_model().fit(texts, y)
    metrics = accuracy_metrics(model, texts, y)

    test_dir = "data/hate3/test"
    test_ids = sorted(f"{test_dir}/{name}"
                      for name in os.listdir(os.path.join(test_root, test_dir))
                      if name.endswith(".txt"))
    test_texts = read_texts(test_root, test_ids)
    preds = model.predict(test_texts)
    with open(out_file, "w", encoding="utf-8", newline="\n") as f:
        for tid, p in zip(test_ids, preds):
            f.write(f"{tid};{p}\n")
    print(f"Wrote {len(test_ids)} predictions to {out_file} "
          f"(class counts: {np.bincount(preds, minlength=5).tolist()})")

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
