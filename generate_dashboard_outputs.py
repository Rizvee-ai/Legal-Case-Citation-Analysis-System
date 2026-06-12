from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"

TRAIN_PATH = DATA_DIR / "train.csv"
RETRIEVAL_EVAL_PATH = RESULT_DIR / "retrieval_evaluation.csv"

BASELINE_COMPARISON_PATH = RESULT_DIR / "baseline_model_comparison.csv"

BASELINE_DASHBOARD_COMPARISON_PATH = RESULT_DIR / "baseline_dashboard_model_comparison.csv"
CLASS_DISTRIBUTION_PATH = RESULT_DIR / "class_distribution.png"
BASELINE_MODEL_COMPARISON_CHART_PATH = RESULT_DIR / "baseline_model_comparison_chart.png"
RETRIEVAL_SUMMARY_PATH = RESULT_DIR / "retrieval_summary.csv"


def save_class_distribution_chart():
    train_df = pd.read_csv(TRAIN_PATH)

    counts = train_df["case_outcome"].value_counts()

    plt.figure(figsize=(12, 6))
    counts.plot(kind="bar")
    plt.title("Training Set Class Distribution")
    plt.xlabel("Citation Relationship Label")
    plt.ylabel("Number of Cases")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(CLASS_DISTRIBUTION_PATH, dpi=300)
    plt.close()


def save_baseline_model_comparison():
    baseline_df = pd.read_csv(BASELINE_COMPARISON_PATH)

    display_cols = [
        "model",
        "val_accuracy",
        "val_weighted_f1",
        "val_macro_f1",
        "test_accuracy",
        "test_weighted_f1",
        "test_macro_f1"
    ]

    baseline_df = baseline_df[display_cols]
    baseline_df.to_csv(BASELINE_DASHBOARD_COMPARISON_PATH, index=False)

    chart_df = baseline_df[
        [
            "model",
            "test_accuracy",
            "test_weighted_f1",
            "test_macro_f1"
        ]
    ].set_index("model")

    ax = chart_df.plot(kind="bar", figsize=(12, 6))
    ax.set_title("Baseline Model Performance Comparison")
    ax.set_xlabel("Baseline Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(BASELINE_MODEL_COMPARISON_CHART_PATH, dpi=300)
    plt.close()

    return baseline_df


def save_retrieval_summary():
    retrieval_df = pd.read_csv(RETRIEVAL_EVAL_PATH)

    summary_df = pd.DataFrame([
        {
            "metric": "top_1_same_outcome_ratio",
            "value": retrieval_df["top_1_same_outcome"].mean()
        },
        {
            "metric": "top_3_contains_same_outcome_ratio",
            "value": retrieval_df["top_3_contains_same_outcome"].mean()
        },
        {
            "metric": "top_5_contains_same_outcome_ratio",
            "value": retrieval_df["top_5_contains_same_outcome"].mean()
        }
    ])

    summary_df.to_csv(RETRIEVAL_SUMMARY_PATH, index=False)

    return summary_df


def generate_dashboard_outputs():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    save_class_distribution_chart()
    baseline_model_df = save_baseline_model_comparison()
    retrieval_summary_df = save_retrieval_summary()

    print("Baseline dashboard outputs generated.")

    print("\nBaseline model comparison:")
    print(baseline_model_df)

    print("\nRetrieval summary:")
    print(retrieval_summary_df)

    print("\nFiles saved:")
    print(BASELINE_DASHBOARD_COMPARISON_PATH)
    print(CLASS_DISTRIBUTION_PATH)
    print(BASELINE_MODEL_COMPARISON_CHART_PATH)
    print(RETRIEVAL_SUMMARY_PATH)


if __name__ == "__main__":
    generate_dashboard_outputs()