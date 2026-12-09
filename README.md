# SMS Spam Detection

An end-to-end, leakage-safe NLP binary text classification pipeline that classifies SMS messages as `SPAM` or `HAM` using TF-IDF feature extraction and classical scikit-learn baselines.

---

## 1. Project Description

This project implements a complete machine learning workflow for SMS spam detection:
- Exploratory data analysis (EDA) of class balance, missing/empty records, exact duplicates, and message length distributions.
- Defensible pre-split deduplication and an 80/20 stratified train/test split (`random_state=42`).
- Leakage-free TF-IDF feature extraction encapsulated inside `sklearn.pipeline.Pipeline`.
- 5-fold stratified cross-validation comparing `DummyClassifier`, `MultinomialNB`, and `LogisticRegression` on training data only.
- Held-out test evaluation, confusion matrix generation, and masked error analysis of false positives and false negatives.
- Serialized inference pipeline (`model.joblib`) and CLI prediction script (`predict.py`).

---

## 2. Dataset Source

- **Dataset:** SMS Spam Collection
- **Records:** 5,574 labeled SMS messages (`ham` and `spam`)
- **Provider:** UCI Machine Learning Repository
- **Official Source:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Local File:** `data/SMSSpamCollection` (tab-delimited)

---

## 3. Requirements

- **Python:** 3.10 or later (verified on Python 3.13.5)
- **Libraries:**
  - `pandas`
  - `numpy`
  - `matplotlib`
  - `seaborn`
  - `scikit-learn`
  - `joblib`

---

## 4. Installation Commands

```bash
git clone https://github.com/Yatharth7651/SMS_Spam_detection.git
cd SMS_Spam_detection
python -m venv .venv
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

---

## 5. Project Structure

```text
SMS_Spam_detection/
│
├── data/
│   └── SMSSpamCollection
│
├── outputs/
│   ├── class_distribution.png
│   ├── message_length_distribution.png
│   ├── confusion_matrix.png
│   └── model_comparison.png
│
├── train.py
├── predict.py
├── model.joblib
├── requirements.txt
├── README.md
└── example_input.txt
```

---

## 6. Preprocessing and Duplicate-Handling Decisions

### Dataset Loading & Integrity Checks
- The tab-delimited file `data/SMSSpamCollection` is loaded with `quoting=csv.QUOTE_NONE` so unescaped quotation marks inside raw SMS texts do not merge rows, preserving all **5,574** labeled messages (`ham`: 4,827, `spam`: 747).
- Label mapping is verified as `{"ham": 0, "spam": 1}`.
- Missing labels, missing messages, and empty/whitespace-only messages were checked: **0** missing or empty records were found.

### Duplicate Handling Policy (Pre-Split)
- **Observation:** The raw dataset contains **403** exact duplicate messages (403 duplicate `(label, message)` rows and 403 duplicate message texts). Checking `groupby("message")["label"].nunique() > 1` confirmed **0** conflicting-label duplicates.
- **Policy:**
  1. Check for any duplicate message text carrying conflicting labels (`ham` and `spam`) and remove any conflicting texts so ambiguous ground truth does not corrupt training or evaluation.
  2. Deduplicate exact message texts (`drop_duplicates(subset=["message"], keep="first")`) **before** splitting. This prevents identical messages from appearing in both the training and test sets, eliminating memorization leakage and inflated test metrics.
- **Cleaned Dataset:** **5,171** unique messages (`ham`: 4,518 [87.37%], `spam`: 653 [12.63%]).

### Exploratory Findings (Deduplicated Data)
1. **Severe Class Imbalance:** `ham` comprises 87.37% (4,518) of unique messages while `spam` comprises only 12.63% (653). Because a naive majority classifier reaches ~87.4% accuracy, minority `spam` precision, recall, and F1-score are critical.
2. **Distinct Message Length Profiles:** `spam` messages are substantially longer (mean **137.71** characters / **23.74** words, median **148.0** characters / **25.0** words) than `ham` messages (mean **70.89** characters / **14.23** words, median **53.0** characters / **11.0** words), and `ham` lengths are strongly right-skewed (`mean > median`).

### Train/Test Split & Feature Extraction
- **Stratified Split:** 80% train / 20% held-out test (`random_state=42`, `stratify=y`):
  - **Train set:** 4,136 messages (`ham`: 3,614, `spam`: 522)
  - **Test set:** 1,035 messages (`ham`: 904, `spam`: 131)
  - **Train/Test exact message overlap:** 0
- **Leakage-Safe Vectorization:** `TfidfVectorizer` is placed inside `sklearn.pipeline.Pipeline` so vocabulary and IDF weights are learned strictly from training folds during cross-validation and from `X_train` only during final fitting.

---

## 7. Models Used

Only the three required baseline models were trained inside `TfidfVectorizer` pipelines:
1. `DummyClassifier(strategy="most_frequent", random_state=42)`
2. `MultinomialNB()`
3. `LogisticRegression(max_iter=1000, random_state=42)`

---

## 8. Cross-Validation Results (5-Fold StratifiedKFold on Training Set)

Using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 4,136 training messages only:

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
| :--- | :---: | :---: | :---: | :---: |
| `DummyClassifier` | 0.8738 ± 0.0006 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| `MultinomialNB` | 0.9500 ± 0.0065 | 1.0000 ± 0.0000 | 0.6034 ± 0.0517 | 0.7513 ± 0.0407 |
| `LogisticRegression` | **0.9647 ± 0.0059** | 0.9950 ± 0.0061 | **0.7240 ± 0.0502** | **0.8370 ± 0.0341** |

Generated comparison chart: `outputs/model_comparison.png`.

---

## 9. Actual Test Metrics (`LogisticRegression`)

Evaluated once on the 1,035 held-out test messages:

| Metric | Value |
| :--- | :---: |
| **Test Accuracy** | **0.9643** |
| **Test Spam Precision** | **0.9608** |
| **Test Spam Recall** | **0.7481** |
| **Test Spam F1-score** | **0.8412** |

### Confusion Matrix (`outputs/confusion_matrix.png`)

| | Predicted Ham | Predicted Spam |
| :--- | :---: | :---: |
| **Actual Ham** | 900 (TN, 87.0%) | 4 (FP, 0.4%) |
| **Actual Spam** | 33 (FN, 3.2%) | 98 (TP, 9.5%) |

### Error Analysis & Operational Trade-off
- **False Positives (4 ham messages blocked as spam):** Legitimate personal or transactional messages are mistakenly filtered out. Blocking real messages carries a high user-experience cost because users may miss urgent calls, OTPs, or personal replies.
- **False Negatives (33 spam messages allowed as ham):** Promotional, teletext, or prize/adult spam messages slip into the inbox. Missed spam causes user annoyance and potential phishing/scam exposure.
- **Example Misclassifications (sensitive substrings masked):**
  - *False Positive* (`Actual=HAM`, `Predicted=SPAM`, `P(spam)=0.5616`): `"Sir, i am waiting for your call, once free please call me."` — words like `"call"` and `"free"` appear frequently in spam, pushing this borderline ham slightly above the 0.50 decision threshold.
  - *False Negative* (`Actual=SPAM`, `Predicted=HAM`, `P(spam)=0.2619`): `"Check Out Choose Your Babe Videos @ [URL] fgkslpoPW fgkslpo"` — obfuscated/rare tokens reduce TF-IDF spam signal.
  - *False Negative* (`Actual=SPAM`, `Predicted=HAM`, `P(spam)=0.1377`): `"Burger King - Wanna play footy at a top stadium? Get 2 Burger King before 1st Sept and go Large or Super with Coca-Cola and walk out a winner"` — conversational promotional phrasing lacks typical spam keywords/shortcodes.

---

## 10. Model Selection Justification

`LogisticRegression` (with `TfidfVectorizer`) was selected because:
1. It achieved the **highest 5-fold CV Spam F1-score (0.8370 vs. 0.7513 for `MultinomialNB` and 0.0000 for `DummyClassifier`)** and highest CV accuracy (0.9647).
2. While `MultinomialNB` obtained 1.0000 CV spam precision, its CV spam recall dropped to 0.6034 (missing ~40% of spam). `LogisticRegression` improved spam recall by +12.06 percentage points (to 0.7240 in CV and 0.7481 on test) while preserving very high precision (0.9950 CV, 0.9608 test — only 4 false positives out of 904 ham messages).
3. In real SMS filtering, `LogisticRegression` provides well-calibrated probabilities and a balanced operational trade-off between minimizing blocked legitimate messages (FP) and catching promotional/scam spam (FN).

---

## 11. Training Instructions

Run the complete EDA, preprocessing, 5-fold CV, test evaluation, plotting, and model serialization workflow:

```bash
python train.py
```

This generates all four figures in `outputs/` and saves the fitted pipeline to `model.joblib`.

---

## 12. Prediction Instructions

Run inference using the serialized `model.joblib` (without retraining):

```bash
python predict.py "<SMS message text>"
```

Invalid inputs (missing CLI argument, empty/whitespace-only strings, or non-string programmatic inputs) are rejected with clear error messages and a non-zero exit code.

---

## 13. Example Prediction

Example prediction (also see `example_input.txt` for a sample input):

```bash
python predict.py "Congratulations! You have won a free prize."
```

Actual output:

```text
Prediction      : SPAM
SPAM probability: 0.7208
HAM probability : 0.2792
```

For the sample in `example_input.txt` (`"Congratulations! You have been selected for a cash reward of Rs. 80000."`), the model outputs `HAM` (`SPAM probability: 0.3666`, `HAM probability: 0.6334`), illustrating domain/era shift since `Rs.` and `80000` are absent from the older UK/Singapore UCI spam vocabulary.

---

## 14. Known Limitations

1. **Bag-of-Words Representation:** Default unigram TF-IDF ignores word order, multi-word context, and semantic similarity, making it vulnerable to conversational spam or intentional spelling obfuscation.
2. **Dataset Era & Domain Shift:** The UCI SMS Spam Collection reflects older SMS patterns (e.g., UK ringtones, teletext, premium shortcodes) and may not generalize as strongly to modern smishing attacks (bank/delivery URLs) without retraining on newer data.
3. **Fixed 0.50 Classification Threshold:** The default probability threshold prioritizes high spam precision (96.08%) at the expense of lower spam recall (74.81%). Adjusting the decision threshold would allow tuning for stricter spam blocking versus fewer false alarms.
4. **Class Imbalance & Small Minority Sample:** With 653 unique spam messages (131 in the test split), recall estimates exhibit noticeable fold-to-fold variance (±0.0502).

---

## 15. Special Reasoning Question

**Question:** *Why can fitting TF-IDF before train/test splitting inflate test performance even if the model never sees test labels?*

**Answer:**
Even though `TfidfVectorizer` is unsupervised and never uses `y_test`, fitting it on the full dataset before splitting causes **feature/distributional data leakage**:
1. **Vocabulary Leakage:** Words that only appear in test messages are included in the fitted vocabulary instead of being treated as out-of-vocabulary (OOV) tokens, artificially giving the classifier knowledge of test-set terms.
2. **IDF Statistic Leakage:** Inverse document frequency (`idf(t)`) is computed using document frequencies across the combined train + test corpus. Test-set term frequencies alter the IDF weights assigned to training features and change feature scaling/regularization.
3. **Optimistic Generalization Estimate:** Because the vectorizer has already adapted to the test distribution's vocabulary and term weights, the evaluated test score underestimates the distribution shift the model will face on truly unseen messages in production.

---

## 16. AI Assistance Disclosure

AI assistance: this project was developed with substantial help from an AI coding assistant (Claude, Anthropic), which drafted the code structure, validation logic, statistical checks and documentation. All results, figures and conclusions come from running the code in this repository, and the submitter has reviewed them and can explain them.
