"""Training, EDA, cross-validation, evaluation, and serialization for SMS Spam Detection."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
DATA_PATH = Path("data") / "SMSSpamCollection"
OUTPUT_DIR = Path("outputs")
MODEL_PATH = Path("model.joblib")
LABEL_MAP = {"ham": 0, "spam": 1}


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the tab-delimited SMS Spam Collection dataset and verify labels."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "message"],
        quoting=csv.QUOTE_NONE,
        encoding="utf-8",
    )
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    unexpected_labels = set(df["label"].unique()) - set(LABEL_MAP.keys())
    if unexpected_labels:
        raise ValueError(f"Unexpected labels encountered: {unexpected_labels}")

    df["target"] = df["label"].map(LABEL_MAP)
    return df


def mask_sensitive_info(text: str) -> str:
    """Mask phone numbers, URLs, emails, amounts, and numeric codes for safe display."""
    masked = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL]", text)
    masked = re.sub(
        r"(?:https?://|www\.)\S+|\b(?:[a-zA-Z0-9-]+\.)+(?:com|co\.uk|net|org|info|biz|uk)\S*",
        "[URL]",
        masked,
        flags=re.IGNORECASE,
    )
    masked = re.sub(r"[£$€]\s?\d+(?:[.,]\d+)?", "[AMOUNT]", masked)
    masked = re.sub(r"\b(?:\+?\d[\d\s-]{6,}\d|\d{5,})\b", "[PHONE/CODE]", masked)
    return masked


def run_eda_and_clean(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Execute Task 1 exploration, document duplicate policy, and save EDA plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TASK 1: EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    print(f"Dataset shape (raw): {df.shape}")
    print("\nDataset info:")
    info_buf = io.StringIO()
    df.info(buf=info_buf)
    print(info_buf.getvalue().strip())

    print("\nLabel mapping verification: {'ham': 0, 'spam': 1}")
    print("Raw class counts:")
    print(df["label"].value_counts().to_string())

    print("\nFirst 10 records:")
    print(df[["label", "target", "message"]].head(10).to_string())

    missing_labels = int(df["label"].isna().sum())
    missing_msgs = int(df["message"].isna().sum())
    empty_msgs = int((df["message"].astype(str).str.strip() == "").sum())
    print(
        f"\nMissing labels: {missing_labels} | Missing messages: {missing_msgs} "
        f"| Empty/whitespace messages: {empty_msgs}"
    )

    if missing_msgs > 0 or empty_msgs > 0:
        df = df.dropna(subset=["message"]).copy()
        df = df[df["message"].astype(str).str.strip() != ""].copy()

    # Duplicate and label-conflict inspection
    exact_row_dups = int(df.duplicated(subset=["label", "message"]).sum())
    exact_text_dups = int(df.duplicated(subset=["message"]).sum())
    label_per_text = df.groupby("message")["label"].nunique()
    conflicting_texts = label_per_text[label_per_text > 1].index.tolist()

    print(f"Exact (label, message) duplicates: {exact_row_dups}")
    print(f"Exact message text duplicates: {exact_text_dups}")
    print(f"Duplicate texts with conflicting labels: {len(conflicting_texts)}")

    print("\nDuplicate handling policy:")
    print(
        "  1. Identify any exact message texts carrying conflicting labels (both ham and spam); "
        "remove conflicting texts if any exist so ambiguous ground truth does not corrupt training/testing."
    )
    print(
        "  2. Deduplicate exact identical message texts (keep='first') BEFORE splitting so that "
        "no identical message can appear in both the training and test sets (preventing train/test leakage)."
    )

    cleaned_df = df.copy()
    if conflicting_texts:
        cleaned_df = cleaned_df[~cleaned_df["message"].isin(conflicting_texts)].copy()
    cleaned_df = cleaned_df.drop_duplicates(subset=["message"], keep="first").reset_index(
        drop=True
    )

    print(
        f"Dataset shape after duplicate removal: {cleaned_df.shape} "
        f"(removed {len(df) - len(cleaned_df)} duplicate rows)"
    )
    print("Cleaned class counts:")
    cleaned_counts = cleaned_df["label"].value_counts()
    for lbl, cnt in cleaned_counts.items():
        pct = 100.0 * cnt / len(cleaned_df)
        print(f"  {lbl}: {cnt} ({pct:.2f}%)")

    # Message length statistics (on deduplicated dataset)
    cleaned_df["char_length"] = cleaned_df["message"].str.len()
    cleaned_df["word_count"] = cleaned_df["message"].str.split().str.len()

    length_stats = cleaned_df.groupby("label")[["char_length", "word_count"]].agg(
        ["mean", "median", "min", "max"]
    )
    print("\nMessage length statistics by class (deduplicated):")
    print(length_stats.round(2).to_string())

    ham_char_mean = cleaned_df.loc[cleaned_df["label"] == "ham", "char_length"].mean()
    ham_char_med = cleaned_df.loc[cleaned_df["label"] == "ham", "char_length"].median()
    spam_char_mean = cleaned_df.loc[cleaned_df["label"] == "spam", "char_length"].mean()
    spam_char_med = cleaned_df.loc[cleaned_df["label"] == "spam", "char_length"].median()

    ham_pct = 100.0 * cleaned_counts["ham"] / len(cleaned_df)
    spam_pct = 100.0 * cleaned_counts["spam"] / len(cleaned_df)

    print("\nKey EDA observations:")
    print(
        f"  1. Severe class imbalance: ham accounts for {cleaned_counts['ham']} "
        f"({ham_pct:.2f}%) messages while spam accounts for {cleaned_counts['spam']} "
        f"({spam_pct:.2f}%) messages. Accuracy alone is therefore misleading, so minority "
        "spam precision, recall, and F1 must guide model selection."
    )
    print(
        f"  2. Spam messages are substantially longer than ham messages: spam has a mean "
        f"length of {spam_char_mean:.2f} characters (median {spam_char_med:.1f}), whereas "
        f"ham has a mean length of {ham_char_mean:.2f} characters (median {ham_char_med:.1f}). "
        f"Ham length is also strongly right-skewed (mean {ham_char_mean:.2f} > median {ham_char_med:.1f})."
    )

    # Plot 1: Class distribution
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7, 5))
    order = ["ham", "spam"]
    counts = [int(cleaned_counts[c]) for c in order]
    colors = ["#4C72B0", "#DD8452"]
    bars = ax.bar(order, counts, color=colors, width=0.55, edgecolor="black", linewidth=0.7)
    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / len(cleaned_df)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 60,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("SMS Class Distribution (After Exact Deduplication)", fontsize=13, pad=12)
    ax.set_xlabel("Class", fontsize=11)
    ax.set_ylabel("Number of Messages", fontsize=11)
    ax.set_ylim(0, max(counts) * 1.16)
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Plot 2: Message length distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for cls, color in zip(order, colors):
        subset = cleaned_df.loc[cleaned_df["label"] == cls, "char_length"]
        axes[0].hist(
            subset,
            bins=40,
            alpha=0.55,
            density=True,
            label=f"{cls} (mean={subset.mean():.1f}, med={subset.median():.0f})",
            color=color,
            edgecolor="white",
        )
    axes[0].set_title("Message Character Length Distribution (Density)", fontsize=12)
    axes[0].set_xlabel("Character Length", fontsize=10)
    axes[0].set_ylabel("Density", fontsize=10)
    axes[0].set_xlim(0, 400)
    axes[0].legend()

    sns.boxplot(
        data=cleaned_df,
        x="label",
        y="char_length",
        order=order,
        hue="label",
        palette={"ham": colors[0], "spam": colors[1]},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Message Character Length by Class", fontsize=12)
    axes[1].set_xlabel("Class", fontsize=10)
    axes[1].set_ylabel("Character Length", fontsize=10)
    axes[1].set_ylim(0, 350)

    fig.tight_layout()
    fig.savefig(output_dir / "message_length_distribution.png", dpi=150)
    plt.close(fig)

    return cleaned_df


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Build the three required baseline pipelines with TfidfVectorizer inside each."""
    return {
        "DummyClassifier": Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("clf", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
            ]
        ),
        "MultinomialNB": Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("clf", MultinomialNB()),
            ]
        ),
        "LogisticRegression": Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
    }


def evaluate_cv(
    pipelines: dict[str, Pipeline],
    X_train: pd.Series,
    y_train: pd.Series,
    output_dir: Path,
) -> tuple[pd.DataFrame, str]:
    """Run 5-fold StratifiedKFold CV on training data only and return comparison table."""
    print("\n" + "=" * 70)
    print("TASK 3: MODEL DEVELOPMENT & 5-FOLD CROSS-VALIDATION (TRAIN ONLY)")
    print("=" * 70)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": make_scorer(accuracy_score),
        "spam_precision": make_scorer(precision_score, pos_label=1, zero_division=0),
        "spam_recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "spam_f1": make_scorer(f1_score, pos_label=1, zero_division=0),
    }

    rows = []
    for name, pipe in pipelines.items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        rows.append(
            {
                "Model": name,
                "Accuracy_Mean": scores["test_accuracy"].mean(),
                "Accuracy_Std": scores["test_accuracy"].std(),
                "Spam_Precision_Mean": scores["test_spam_precision"].mean(),
                "Spam_Precision_Std": scores["test_spam_precision"].std(),
                "Spam_Recall_Mean": scores["test_spam_recall"].mean(),
                "Spam_Recall_Std": scores["test_spam_recall"].std(),
                "Spam_F1_Mean": scores["test_spam_f1"].mean(),
                "Spam_F1_Std": scores["test_spam_f1"].std(),
            }
        )

    cv_df = pd.DataFrame(rows)
    display_df = pd.DataFrame(
        {
            "Model": cv_df["Model"],
            "Accuracy": cv_df.apply(
                lambda r: f"{r['Accuracy_Mean']:.4f} +/- {r['Accuracy_Std']:.4f}", axis=1
            ),
            "Spam Precision": cv_df.apply(
                lambda r: f"{r['Spam_Precision_Mean']:.4f} +/- {r['Spam_Precision_Std']:.4f}",
                axis=1,
            ),
            "Spam Recall": cv_df.apply(
                lambda r: f"{r['Spam_Recall_Mean']:.4f} +/- {r['Spam_Recall_Std']:.4f}",
                axis=1,
            ),
            "Spam F1": cv_df.apply(
                lambda r: f"{r['Spam_F1_Mean']:.4f} +/- {r['Spam_F1_Std']:.4f}", axis=1
            ),
        }
    )
    print(display_df.to_string(index=False))

    # Plot model comparison
    metrics_to_plot = [
        ("Accuracy_Mean", "Accuracy"),
        ("Spam_Precision_Mean", "Spam Precision"),
        ("Spam_Recall_Mean", "Spam Recall"),
        ("Spam_F1_Mean", "Spam F1"),
    ]
    plot_df = cv_df.melt(
        id_vars="Model",
        value_vars=[m[0] for m in metrics_to_plot],
        var_name="MetricKey",
        value_name="Score",
    )
    key_to_label = dict(metrics_to_plot)
    plot_df["Metric"] = plot_df["MetricKey"].map(key_to_label)

    fig, ax = plt.subplots(figsize=(9, 5.4))
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", ax=ax, palette="Set2")
    ax.set_title("5-Fold Stratified CV Comparison (Training Set)", fontsize=13, pad=28)
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Mean Score", fontsize=11)
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.legend(
        title=None,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=3,
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    best_idx = int(cv_df["Spam_F1_Mean"].idxmax())
    best_model_name = str(cv_df.loc[best_idx, "Model"])
    print(f"\nSelected model based on highest 5-fold CV Spam F1: {best_model_name}")
    return cv_df, best_model_name


def evaluate_final_model(
    model: Pipeline,
    model_name: str,
    X_test: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Evaluate the selected pipeline once on the held-out test set and analyze errors."""
    print("\n" + "=" * 70)
    print(f"TASK 4: FINAL TEST SET EVALUATION & ERROR ANALYSIS ({model_name})")
    print("=" * 70)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print(f"Test Accuracy      : {acc:.4f}")
    print(f"Test Spam Precision: {prec:.4f}")
    print(f"Test Spam Recall   : {rec:.4f}")
    print(f"Test Spam F1-score : {f1:.4f}")
    print(f"\nConfusion Matrix (rows=actual [ham, spam], cols=predicted [ham, spam]):")
    print(f"  TN (ham -> ham)  : {tn}")
    print(f"  FP (ham -> spam) : {fp}")
    print(f"  FN (spam -> ham) : {fn}")
    print(f"  TP (spam -> spam): {tp}")

    # Plot labeled confusion matrix
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cm_sum = cm.sum()
    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{cm[i, j]}\n({100.0 * cm[i, j] / cm_sum:.1f}%)"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=["Predicted Ham", "Predicted Spam"],
        yticklabels=["Actual Ham", "Actual Spam"],
        cbar=False,
        linewidths=0.8,
        linecolor="gray",
        ax=ax,
    )
    ax.set_title(f"Test Confusion Matrix - {model_name}", fontsize=13, pad=12)
    ax.set_ylabel("Actual Label", fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Error analysis with sensitive-substring masking
    results_df = pd.DataFrame(
        {
            "message": X_test.values,
            "actual": y_test.values,
            "predicted": y_pred,
            "spam_prob": y_prob,
        }
    )
    misclassified = results_df[results_df["actual"] != results_df["predicted"]].copy()
    false_positives = misclassified[misclassified["actual"] == 0]
    false_negatives = misclassified[misclassified["actual"] == 1]

    print(
        f"\nTotal misclassified test messages: {len(misclassified)} "
        f"(False Positives: {len(false_positives)}, False Negatives: {len(false_negatives)})"
    )

    inv_map = {0: "HAM", 1: "SPAM"}
    examples = []
    if not false_positives.empty:
        examples.append(false_positives.iloc[0])
    for _, row in false_negatives.head(4).iterrows():
        if len(examples) < 5:
            examples.append(row)
    if len(examples) < 3:
        for _, row in misclassified.iterrows():
            if len(examples) < 3:
                examples.append(row)

    print("\nSample misclassified test messages (sensitive substrings masked):")
    for idx, row in enumerate(examples, start=1):
        err_type = (
            "False Positive (Ham blocked as Spam)"
            if row["actual"] == 0
            else "False Negative (Spam allowed as Ham)"
        )
        masked_msg = mask_sensitive_info(str(row["message"]))
        print(
            f"  [{idx}] {err_type} | Actual={inv_map[int(row['actual'])]}, "
            f"Predicted={inv_map[int(row['predicted'])]}, P(spam)={row['spam_prob']:.4f}"
        )
        print(f"      Message: {masked_msg}")

    print("\nOperational trade-off summary:")
    print(
        "  - False Positive (ham blocked): A legitimate personal or transactional message is "
        "wrongly filtered as spam, which carries a high user-experience cost (missed important SMS)."
    )
    print(
        "  - False Negative (spam allowed): A promotional or phishing spam message bypasses the "
        "filter and reaches the user's inbox, creating annoyance or security exposure."
    )


def main() -> None:
    raw_df = load_dataset(DATA_PATH)
    cleaned_df = run_eda_and_clean(raw_df, OUTPUT_DIR)

    print("\n" + "=" * 70)
    print("TASK 2: PREPROCESSING AND STRATIFIED 80/20 SPLIT")
    print("=" * 70)
    X = cleaned_df["message"]
    y = cleaned_df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    overlap = set(X_train).intersection(set(X_test))
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping messages between train and test!"
    print(f"Train size: {len(X_train)} (spam={int(y_train.sum())}, ham={int((y_train == 0).sum())})")
    print(f"Test size : {len(X_test)} (spam={int(y_test.sum())}, ham={int((y_test == 0).sum())})")
    print(f"Train/test exact message overlap: {len(overlap)}")

    pipelines = build_candidate_pipelines()
    _, best_model_name = evaluate_cv(pipelines, X_train, y_train, OUTPUT_DIR)

    # Fit selected pipeline strictly on full training data
    selected_pipeline = build_candidate_pipelines()[best_model_name]
    selected_pipeline.fit(X_train, y_train)

    evaluate_final_model(selected_pipeline, best_model_name, X_test, y_test, OUTPUT_DIR)

    print("\n" + "=" * 70)
    print("TASK 5: MODEL SERIALIZATION")
    print("=" * 70)
    joblib.dump(selected_pipeline, MODEL_PATH)
    print(f"Saved complete TF-IDF + {best_model_name} pipeline to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
