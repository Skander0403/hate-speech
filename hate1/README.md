# Task 1 – Hate speech classification (hate1)

**Goal:** sort English tweets into 3 classes: Normal (0), Offensive (1) and Hate (2).
Submissions are graded by **balanced accuracy (BACC)**.

## Data
- 27,438 labelled training tweets, 6,860 test tweets.
- The classes are very unbalanced: Normal 78.9%, Offensive 18.7%, Hate 2.4%.
  A model that always predicts "Normal" gets high accuracy but a very poor BACC, so the
  rare Hate class decides the score.
- Only the task 1 data is used.

## Approach
1. **Baseline:** logistic regression on the provided bag-of-words features.
   It reached a CV BACC of 0.697.
2. **Text features:** we built our own features from the raw tweet text and combined two
   TF-IDF representations, fitted on the train and the unlabelled test tweets:
   - word n-grams (1–2 words)
   - character n-grams (2–5 characters, `char_wb`), which still match misspellings,
     slang, censored words ("f*ck") and hashtags
3. **Classifier:** logistic regression (C=1) with `class_weight="balanced"`, so mistakes
   on rare classes cost more.
4. **Class biases:** before taking the most likely class, we add biases to the
   log-probabilities. They are tuned on out-of-fold predictions: +0.5 for Offensive and
   +2.0 for Hate.

We also tested higher C values, linear SVMs, blends and pseudo-labelling of the test
tweets. All of them scored lower than or did not beat this model.

## Evaluation
5-fold stratified cross-validation (seed 42). In each fold the biases are tuned on the
other folds only, so the estimate is not inflated by the tuning.

| | accuracy | balanced accuracy |
|---|---|---|
| train (scored on the tweets it was trained on, optimistic) | 0.9008 | 0.9432 |
| test estimate (5-fold CV) | 0.8149 | 0.7899 |
| real test | ? | ? (labels hidden) |

## How to run
```bash
python hate1.py cv train test                             # compare models with CV
python hate1.py predict train test hate1-predictions.csv  # train on all data, predict test
```
Output files:
- `hate1-predictions.csv`: the submission file, one `data/hate1/test/<id>.txt;<label>`
  line per tweet
- `hate1-predictions_readable.csv`: an accuracy summary on top, then every test tweet
  with its label, class name and text
