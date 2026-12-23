"""Hate speech classification (hate1): Normal (0), Offensive (1), Hate (2).

Uses only the task 1 train tweets and the (unlabelled) task 1 test tweets.

Usage:
    python hate1.py cv      <train_root> <test_root>             # compare models with CV
    python hate1.py predict <train_root> <test_root> <out_file>  # train on all data, predict test

<train_root> is the folder containing hate1-train.labels and data/hate1/train/.
<test_root> is the folder containing data/hate1/test/.
"""
import csv
import itertools
import os
import sys

import numpy as np
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB

SEED = 42
N_FOLDS = 5
CLASS_NAMES = ["Normal", "Offensive", "Hate"]
BEST = "lr"  # chosen with `cv`
NB_WEIGHT = 0.5
PSEUDO_CONFIDENCE = 0.9
PSEUDO_WEIGHT = 0.5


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


def read_test(test_root):
    test_dir = "data/hate1/test"
    ids = sorted(f"{test_dir}/{name}" for name in os.listdir(os.path.join(test_root, test_dir))
                 if name.endswith(".txt"))
    return ids, read_texts(test_root, ids)


def fit_models(train_texts, y, unlabelled, score_texts):
    """Fit on labelled tweets (TF-IDF also sees `unlabelled`); log-probs for `score_texts`.

    Returns {"lr", "nb", "pseudo"} where "pseudo" is the logistic regression refit with the
    confidently predicted unlabelled tweets added as extra, lower-weight training data.
    """
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000,
                           sublinear_tf=True, dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                           max_features=150000, sublinear_tf=True, dtype=np.float32)
    corpus = train_texts + unlabelled
    A_all = hstack([word.fit_transform(corpus), char.fit_transform(corpus)]).tocsr()
    A, U = A_all[:len(train_texts)], A_all[len(train_texts):]
    S = hstack([word.transform(score_texts), char.transform(score_texts)]).tocsr()

    lr = LogisticRegression(C=1, class_weight="balanced", max_iter=300).fit(A, y)
    nb = ComplementNB(alpha=0.3).fit(A, y)

    proba = lr.predict_proba(U)
    sure = proba.max(axis=1) >= PSEUDO_CONFIDENCE
    weights = np.r_[np.ones(len(y)), np.full(sure.sum(), PSEUDO_WEIGHT)]
    pseudo = LogisticRegression(C=1, class_weight="balanced", max_iter=300).fit(
        vstack([A, U[sure]]), np.r_[y, proba[sure].argmax(axis=1)], sample_weight=weights)
    print(f"  pseudo-labelled {sure.sum()} of {len(unlabelled)}: "
          f"{np.bincount(proba[sure].argmax(axis=1), minlength=3).tolist()}", flush=True)
    return {"lr": lr.predict_log_proba(S), "nb": nb.predict_log_proba(S),
            "pseudo": pseudo.predict_log_proba(S)}


def blends(out):
    return {"lr": out["lr"], "lr+nb": out["lr"] + NB_WEIGHT * out["nb"],
            "lr+pseudo": out["pseudo"], "lr+nb+pseudo": out["pseudo"] + NB_WEIGHT * out["nb"]}


def tune_biases(log_proba, y):
    """Class biases on the log-probs that maximise balanced accuracy."""
    best, bias = -1, None
    for off, hate in itertools.product(np.arange(-1, 2.01, 0.25), np.arange(0, 4.01, 0.25)):
        score = balanced_accuracy_score(y, (log_proba + [0, off, hate]).argmax(axis=1))
        if score > best:
            best, bias = score, [0, off, hate]
    return bias


def out_of_fold(texts, y, unlabelled_test):
    """Held-out log-probs per blend. Test tweets and the held-out fold act as unlabelled data."""
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = {}
    for k, (tr, te) in enumerate(cv.split(texts, y)):
        held_out = [texts[i] for i in te]
        out = fit_models([texts[i] for i in tr], y[tr], held_out + unlabelled_test, held_out)
        for name, log_proba in blends(out).items():
            oof.setdefault(name, np.zeros((len(y), 3)))[te] = log_proba
        print(f"  fold {k + 1}/{N_FOLDS} done", flush=True)
    return oof


def fair_predictions(log_proba, y):
    """Predictions where each fold's biases were tuned on the other folds only."""
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    preds = np.zeros(len(y), dtype=int)
    for tr, te in cv.split(log_proba, y):
        preds[te] = (log_proba[te] + tune_biases(log_proba[tr], y[tr])).argmax(axis=1)
    return preds


def cross_validate(train_root, test_root):
    ids, y = read_labels(train_root)
    texts = read_texts(train_root, ids)
    _, test_texts = read_test(test_root)
    print("Data loaded", flush=True)
    for name, log_proba in out_of_fold(texts, y, test_texts).items():
        preds = fair_predictions(log_proba, y)
        print(f"{name:14s} BACC = {balanced_accuracy_score(y, preds):.4f} recall = "
              f"{np.round(recall_score(y, preds, average=None), 3).tolist()} "
              f"biases = {tune_biases(log_proba, y)}", flush=True)


def write_readable(out_file, test_ids, preds, test_texts, metrics):
    """Human-readable copy (not for submission): accuracy summary on top, a blank line,
    then one row per test tweet with its label, class name and full text."""
    rows = [["metric", "accuracy", "balanced accuracy", "note"],
            ["train", f"{metrics['train'][0]:.4f}", f"{metrics['train'][1]:.4f}",
             "model scored on the tweets it was trained on (optimistic)"],
            ["test (estimate)", f"{metrics['cv'][0]:.4f}", f"{metrics['cv'][1]:.4f}",
             f"{N_FOLDS}-fold cross-validation on the training data: expected score on the test set"],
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
    test_ids, test_texts = read_test(test_root)
    print("Data loaded", flush=True)

    oof = out_of_fold(texts, y, test_texts)[BEST]
    bias = tune_biases(oof, y)
    cv_preds = fair_predictions(oof, y)

    scored = blends(fit_models(texts, y, test_texts, test_texts + texts))[BEST] + bias
    preds = scored[:len(test_texts)].argmax(axis=1)
    train_preds = scored[len(test_texts):].argmax(axis=1)
    metrics = {"train": (accuracy_score(y, train_preds), balanced_accuracy_score(y, train_preds)),
               "cv": (accuracy_score(y, cv_preds), balanced_accuracy_score(y, cv_preds))}

    with open(out_file, "w", encoding="utf-8", newline="\n") as f:
        for tid, p in zip(test_ids, preds):
            f.write(f"{tid};{p}\n")
    print(f"Wrote {len(test_ids)} predictions to {out_file} "
          f"(class counts: {np.bincount(preds, minlength=3).tolist()}, biases: {bias})")

    write_readable(out_file, test_ids, preds, test_texts, metrics)
    print(f"Train:           accuracy {metrics['train'][0]:.4f}, BACC {metrics['train'][1]:.4f}")
    print(f"Test (CV est.):  accuracy {metrics['cv'][0]:.4f}, BACC {metrics['cv'][1]:.4f}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "cv":
        cross_validate(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 5 and sys.argv[1] == "predict":
        predict(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print(__doc__)
        sys.exit(1)
