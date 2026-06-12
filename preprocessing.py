from pathlib import Path
import re
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "legal_text_classification.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DATA_PATH = PROCESSED_DIR / "processed_legal_cases.csv"
TRAIN_PATH = PROCESSED_DIR / "train.csv"
VAL_PATH = PROCESSED_DIR / "val.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"


def clean_text(text):
    text = str(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip().lower()
    return text


def preprocess_data():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_DATA_PATH)

    df = df[["case_id", "case_outcome", "case_title", "case_text"]]
    df = df.dropna(subset=["case_text"])
    df = df.drop_duplicates(subset=["case_text"])

    df["case_text_clean"] = df["case_text"].apply(clean_text)
    df["case_title_clean"] = df["case_title"].apply(clean_text)
    df["text_length"] = df["case_text_clean"].str.split().str.len()

    df = df[df["case_text_clean"].str.len() > 0]

    df.to_csv(PROCESSED_DATA_PATH, index=False)

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["case_outcome"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["case_outcome"]
    )

    train_df.to_csv(TRAIN_PATH, index=False)
    val_df.to_csv(VAL_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print("Processed data saved:")
    print(PROCESSED_DATA_PATH)

    print("\nDataset sizes:")
    print("Train:", train_df.shape)
    print("Validation:", val_df.shape)
    print("Test:", test_df.shape)

    print("\nTrain label distribution:")
    print(train_df["case_outcome"].value_counts())

    print("\nValidation label distribution:")
    print(val_df["case_outcome"].value_counts())

    print("\nTest label distribution:")
    print(test_df["case_outcome"].value_counts())


if __name__ == "__main__":
    preprocess_data()