# Task 3 – Hate speech knows no borders (hate3)

**Goal:** classify the topic of **Turkish** tweets into 5 classes: Religion (0),
Gender (1), Race (2), Politics (3) and Sports (4).
Submissions are graded by **balanced accuracy (BACC)**.

## Data
- 48,248 labelled training tweets, 12,062 test tweets.
- The classes are roughly balanced (18–21% each), so no class correction was needed.

## Approach
1. **Language-independent features:** we don't speak Turkish, so we used TF-IDF features
   that work for any language:
   - word n-grams (1–2 words)
   - character n-grams (2–5 characters, `char_wb`)

   Character n-grams suit Turkish especially well because Turkish attaches suffixes to
   word stems ("müslüman", "müslümanlar", "müslümanların"). Whole words rarely repeat,
   but their pieces do.
2. **Classifier:** a linear SVM (`LinearSVC`, C=1, `class_weight="balanced"`).
   Logistic regression ran out of memory on 48k tweets × 500k features, while the SVM
   gives comparable results with far less memory.
3. **Tried but not used:** Turkish-specific cleaning (correct lowercasing of I/ı and
   İ/i, and replacing links and @mentions). It scored slightly *worse* in CV, so we
   kept plain lowercasing.

## Evaluation
5-fold stratified cross-validation (seed 42), keeping the same topic mix in every fold.

| | accuracy | balanced accuracy |
|---|---|---|
| train (scored on the tweets it was trained on, optimistic) | 1.0000 | 1.0000 |
| test estimate (5-fold CV) | 0.9745 | 0.9740 |
| real test | ? | ? (labels hidden) |

## How to run
```bash
python hate3.py cv train                                  # 5-fold CV balanced accuracy
python hate3.py predict train test hate3-predictions.csv  # train on all, predict test
```
Output files:
- `hate3-predictions.csv`: the submission file, one `data/hate3/test/<id>.txt;<label>`
  line per tweet
- `hate3-predictions_readable.csv`: an accuracy summary on top, then every test tweet
  with its label, topic name and text
