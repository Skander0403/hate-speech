"""Hate speech in practice (hate2): Normal (0), Offensive (1), Hate (2) from raw tweets.

Usage:
    python hate2.py cv      <train_root>                         # CV score + tuned class biases
    python hate2.py predict <train_root> <test_root> <out_file>  # tune, train on all, predict test

<train_root> is the folder containing the *.labels file and data/hate2/train/.
<test_root> is the folder containing data/hate2/test/.

Model: word (1-2) + character (2-5) TF-IDF n-grams, class-balanced logistic regression.
On top of that, per-class biases are added to the log-probabilities before the argmax.
They are tuned on out-of-fold predictions to maximise balanced accuracy, which matters
because the rare Hate class is otherwise under-predicted (+0.06 BACC on hate1).
"""
import csv
import glob
import itertools
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline, make_union

SEED = 42
BIAS_GRID = np.arange(0, 3.01, 0.25)
CLASS_NAMES = ["Normal", "Offensive", "Hate"]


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
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=100000,
                        sublinear_tf=True),
        TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                        max_features=200000, sublinear_tf=True, dtype=np.float32),
    )
    clf = LogisticRegression(C=1, class_weight="balanced", max_iter=3000)
    return make_pipeline(features, clf)


def apply_bias(log_proba, bias):
    return (log_proba + bias).argmax(axis=1)


def tune_bias(texts, y, n_splits=5):
    """Out-of-fold log-probas, then grid-search biases for classes 1 and 2."""
    texts = np.array(texts, dtype=object)
    oof = np.zeros((len(y), 3))
    fold_ids = np.zeros(len(y), dtype=int)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(cv.split(texts, y)):
        model = make_model().fit(texts[tr], y[tr])
        oof[te] = model.predict_log_proba(texts[te])
        fold_ids[te] = k
        print(f"  fold {k + 1}/{n_splits} done", flush=True)

    def score(bias):
        preds = apply_bias(oof, bias)
        return np.mean([balanced_accuracy_score(y[fold_ids == k], preds[fold_ids == k])
                        for k in range(n_splits)])

    def accuracy(bias):
        preds = apply_bias(oof, bias)
        return np.mean([np.mean(y[fold_ids == k] == preds[fold_ids == k])
                        for k in range(n_splits)])

    def describe_folds(bias):
        preds = apply_bias(oof, bias)
        return [(f"fold {k + 1}", np.sum(fold_ids != k), np.sum(fold_ids == k),
                 np.mean(y[fold_ids == k] == preds[fold_ids == k]),
                 balanced_accuracy_score(y[fold_ids == k], preds[fold_ids == k]),
                 class_counts(y[fold_ids == k]))
                for k in range(n_splits)]

    no_bias = np.zeros(3)
    best = max((np.array([0, b1, b2]) for b1, b2 in itertools.product(BIAS_GRID, BIAS_GRID)),
               key=score)
    return no_bias, score(no_bias), best, score(best), accuracy(best), describe_folds(best)


def cross_validate(root):
    ids, y = read_labels(root)
    print(f"{len(y)} tweets, class counts: {np.bincount(y, minlength=3).tolist()}")
    _, base, bias, tuned, _, _ = tune_bias(read_texts(root, ids), y)
    print(f"BACC without bias: {base:.4f}")
    print(f"BACC with bias {bias.tolist()}: {tuned:.4f}")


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
    print("Tuning class biases with 5-fold CV ...")
    _, _, bias, tuned, cv_acc, folds = tune_bias(texts, y)
    print(f"Using bias {bias.tolist()} (CV BACC {tuned:.4f})")

    model = make_model().fit(texts, y)
    train_pred = model.classes_[apply_bias(model.predict_log_proba(texts), bias)]
    metrics = {"train": (accuracy_score(y, train_pred), balanced_accuracy_score(y, train_pred)),
               "cv": (cv_acc, tuned), "folds": folds}
    test_dir = "data/hate2/test"
    test_ids = sorted(f"{test_dir}/{name}"
                      for name in os.listdir(os.path.join(test_root, test_dir))
                      if name.endswith(".txt"))
    test_texts = read_texts(test_root, test_ids)
    preds = apply_bias(model.predict_log_proba(test_texts), bias)
    preds = model.classes_[preds]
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
