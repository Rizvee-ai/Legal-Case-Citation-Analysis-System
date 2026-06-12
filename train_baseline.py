from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    ConfusionMatrixDisplay
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

TRAIN_PATH = DATA_DIR / "train.csv"
VAL_PATH = DATA_DIR / "val.csv"
TEST_PATH = DATA_DIR / "test.csv"


def load_data():
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    test_df = pd.read_csv(TEST_PATH)
    return train_df, val_df, test_df


def build_models():
    models = {
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ]),
        "svm": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)),
            ("clf", LinearSVC(class_weight="balanced"))
        ]),
        "naive_bayes": Pipeline([
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2)),
            ("clf", MultinomialNB())
        ])
    }
    return models


def evaluate_model(model, x, y):
    pred = model.predict(x)

    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        y,
        pred,
        average="weighted",
        zero_division=0
    )

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y,
        pred,
        average="macro",
        zero_division=0
    )

    result = {
        "accuracy": accuracy_score(y, pred),
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1
    }

    return result, pred


def save_confusion_matrix(y_true, y_pred, labels, output_path, title):
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=labels,
        xticks_rotation=45,
        ax=ax
    )
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_classification_report(y_true, y_pred, output_path):
    report = classification_report(y_true, y_pred, zero_division=0)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)


def save_predictions(test_df, predictions, output_path):
    prediction_df = test_df[["case_id", "case_title", "case_outcome"]].copy()
    prediction_df["predicted_citation_relationship"] = predictions
    prediction_df.to_csv(output_path, index=False)


def train_baselines():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = load_data()

    x_train = train_df["case_text_clean"]
    y_train = train_df["case_outcome"]

    x_val = val_df["case_text_clean"]
    y_val = val_df["case_outcome"]

    x_test = test_df["case_text_clean"]
    y_test = test_df["case_outcome"]

    labels = sorted(test_df["case_outcome"].unique())
    models = build_models()

    comparison_rows = []

    best_model_name = None
    best_model = None
    best_test_pred = None
    best_val_f1 = -1

    for model_name, model in models.items():
        print("Training:", model_name)

        model.fit(x_train, y_train)

        val_result, _ = evaluate_model(model, x_val, y_val)
        test_result, test_pred = evaluate_model(model, x_test, y_test)

        comparison_rows.append({
            "model": model_name,
            "val_accuracy": val_result["accuracy"],
            "val_weighted_precision": val_result["weighted_precision"],
            "val_weighted_recall": val_result["weighted_recall"],
            "val_weighted_f1": val_result["weighted_f1"],
            "val_macro_precision": val_result["macro_precision"],
            "val_macro_recall": val_result["macro_recall"],
            "val_macro_f1": val_result["macro_f1"],
            "test_accuracy": test_result["accuracy"],
            "test_weighted_precision": test_result["weighted_precision"],
            "test_weighted_recall": test_result["weighted_recall"],
            "test_weighted_f1": test_result["weighted_f1"],
            "test_macro_precision": test_result["macro_precision"],
            "test_macro_recall": test_result["macro_recall"],
            "test_macro_f1": test_result["macro_f1"]
        })

        joblib.dump(model, MODEL_DIR / f"baseline_{model_name}.joblib")

        save_predictions(
            test_df,
            test_pred,
            RESULT_DIR / f"test_predictions_{model_name}.csv"
        )

        save_classification_report(
            y_test,
            test_pred,
            RESULT_DIR / f"classification_report_{model_name}.txt"
        )

        save_confusion_matrix(
            y_test,
            test_pred,
            labels,
            RESULT_DIR / f"confusion_matrix_{model_name}.png",
            f"Confusion Matrix - {model_name}"
        )

        if val_result["weighted_f1"] > best_val_f1:
            best_val_f1 = val_result["weighted_f1"]
            best_model_name = model_name
            best_model = model
            best_test_pred = test_pred

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_df.to_csv(RESULT_DIR / "baseline_model_comparison.csv", index=False)
    comparison_df.to_csv(RESULT_DIR / "model_comparison.csv", index=False)

    joblib.dump(best_model, MODEL_DIR / "best_baseline_model.joblib")

    save_predictions(
        test_df,
        best_test_pred,
        RESULT_DIR / "test_predictions_best_baseline.csv"
    )

    save_classification_report(
        y_test,
        best_test_pred,
        RESULT_DIR / "classification_report_best_baseline.txt"
    )

    print("\nBaseline model comparison:")
    print(comparison_df)

    print("\nBest baseline model:")
    print(best_model_name)

    print("\nFiles saved to:")
    print(MODEL_DIR)
    print(RESULT_DIR)


if __name__ == "__main__":
    train_baselines()