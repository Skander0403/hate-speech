# Task 2 – Hate speech in practice (hate2)

**Goal:** same 3 classes as Task 1, Normal (0), Offensive (1) and Hate (2), but this
time only the raw tweet texts are given, with no prepared features.
Submissions are graded by **balanced accuracy (BACC)**.

## Approach
We reused the best model from Task 1 and made the class correction data-driven instead
of hand-picked:

1. **Features:** TF-IDF on word n-grams (1–2 words) combined with TF-IDF on character
   n-grams (2–5 characters, `char_wb`). The character n-grams handle misspellings, slang
   and censored words.
2. **Classifier:** logistic regression (C=1) with `class_weight="balanced"`.
3. **Tuned class biases:** before taking the most likely class, a bias is added to the
   log-probability of each class.
   - The biases were searched on a grid from 0 to 3 in steps of 0.25, for Offensive
     and Hate.
   - They were chosen on **out-of-fold predictions**: every training tweet is predicted
     by a model that never saw it during training.
   - Best biases: Normal 0, Offensive 0.5, Hate 1.75. These push the model towards the
     rare classes, which is what balanced accuracy rewards.
4. The final model is trained on all training tweets and then applied to the test
   tweets with these biases.

## Evaluation
5-fold stratified cross-validation (seed 42), keeping the same class mix in every fold.

| | accuracy | balanced accuracy |
|---|---|---|
| train (scored on the tweets it was trained on, optimistic) | 0.9169 | 0.9555 |
| test estimate (5-fold CV) | 0.8427 | 0.7816 |
| real test | ? | ? (labels hidden) |

The biases were tuned on the same folds, so the CV estimate may be slightly optimistic.

## How to run
```bash
python hate2.py cv train                                  # CV score + tuned biases
python hate2.py predict train test hate2-predictions.csv  # tune, train on all, predict test
```
Output files:
- `hate2-predictions.csv`: the submission file, one `data/hate2/test/<id>.txt;<label>`
  line per tweet
- `hate2-predictions_readable.csv`: an accuracy summary on top, then every test tweet
  with its label, class name and text
