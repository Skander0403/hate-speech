# Hate Speech Detection
Tweet classification, metric = balanced accuracy.
- hate1: English Normal/Offensive/Hate - TF-IDF (word+char) + LogReg + class biases (CV ~0.79, test 0.777)
- hate2: same setting, raw text only (CV 0.782)
- hate3: Turkish tweets, 5 topics - TF-IDF + LinearSVC (CV 0.974)
Usage: `python hateX.py cv <train_root>` / `python hateX.py predict <train_root> <test_root> <out>`
Course data is not included.

## License
All rights reserved. This code is shared for viewing only; you may not copy, reuse, or submit it, in whole or in part. See [LICENSE](LICENSE).
