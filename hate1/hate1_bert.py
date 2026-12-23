"""Hate speech classification (hate1) with a fine-tuned DistilBERT. Uses only task 1 data.

Trains on 90% of the train tweets, tunes class biases on the other 10% (which also gives the
BACC estimate) and writes predictions for the test tweets.

Usage:
    python hate1_bert.py <train_root> <test_root> <out_file> [epochs]
"""
import itertools
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "distilbert-base-uncased"
MAX_LEN = 64
BATCH = 32
LR = 3e-5
SEED = 42


def read_all(train_root, test_root):
    ids, y = [], []
    with open(os.path.join(train_root, "hate1-train.labels"), encoding="utf-8") as f:
        for line in f:
            tid, label = line.strip().rsplit(";", 1)
            ids.append(tid)
            y.append(int(label))
    read = lambda root, tid: open(os.path.join(root, tid), encoding="utf-8", errors="replace").read()
    texts = [read(train_root, t) for t in ids]
    test_dir = "data/hate1/test"
    test_ids = sorted(f"{test_dir}/{n}" for n in os.listdir(os.path.join(test_root, test_dir))
                      if n.endswith(".txt"))
    return texts, np.array(y), test_ids, [read(test_root, t) for t in test_ids]


def log_probs(model, tok, texts, device):
    model.eval()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), 3))
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            idx = order[i:i + 128]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=MAX_LEN, padding=True,
                      return_tensors="pt").to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(**enc).logits
            out[idx] = torch.log_softmax(logits.float(), dim=1).cpu().numpy()
    return out


def tune_biases(log_proba, y):
    best, bias = -1, None
    for off, hate in itertools.product(np.arange(-2, 2.01, 0.25), np.arange(-2, 4.01, 0.25)):
        score = balanced_accuracy_score(y, (log_proba + [0, off, hate]).argmax(axis=1))
        if score > best:
            best, bias = score, [0, off, hate]
    return bias, best


def main(train_root, test_root, out_file, epochs=2):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts, y, test_ids, test_texts = read_all(train_root, test_root)
    print(f"Data loaded, device {device}", flush=True)
    tr, va = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y, random_state=SEED)
    va_texts = [texts[i] for i in va]

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3).to(device)
    # square-root class weights: full inverse weights make training unstable with 2% Hate
    counts = np.bincount(y[tr])
    weight = torch.tensor(np.sqrt(counts.max() / counts), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    steps = epochs * (len(tr) // BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))

    rng = np.random.default_rng(SEED)
    start = time.time()
    best_score, best_state, best_bias = -1, None, None
    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for b in range(len(tr) // BATCH):
            idx = perm[b * BATCH:(b + 1) * BATCH]
            enc = tok([texts[i] for i in idx], truncation=True, max_length=MAX_LEN, padding=True,
                      return_tensors="pt").to(device)
            labels = torch.tensor(y[idx], device=device)
            opt.zero_grad()
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(**enc).logits, labels)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if b % 100 == 0:
                print(f"  epoch {epoch + 1} step {b}/{len(tr) // BATCH} loss {loss.item():.3f} "
                      f"{time.time() - start:.0f}s", flush=True)
        va_lp = log_probs(model, tok, va_texts, device)
        bias, score = tune_biases(va_lp, y[va])
        print(f"epoch {epoch + 1}: validation BACC {score:.4f} biases {bias} recall "
              f"{np.round(recall_score(y[va], (va_lp + bias).argmax(axis=1), average=None), 3).tolist()}",
              flush=True)
        if score > best_score:
            best_score, best_bias = score, bias
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    preds = (log_probs(model, tok, test_texts, device) + best_bias).argmax(axis=1)
    with open(out_file, "w", encoding="utf-8", newline="\n") as f:
        for tid, p in zip(test_ids, preds):
            f.write(f"{tid};{p}\n")
    print(f"Wrote {len(test_ids)} predictions to {out_file}, class counts "
          f"{np.bincount(preds, minlength=3).tolist()}, validation BACC {best_score:.4f}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) == 5 else 2)
