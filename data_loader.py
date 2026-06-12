import pandas as pd


DATA_PATH = "../data/raw/legal_text_classification.csv"


def load_raw_data():
    df = pd.read_csv(DATA_PATH)
    return df


def inspect_data(df):
    print("Dataset shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nLabel distribution:")
    print(df["case_outcome"].value_counts())

    print("\nSample data:")
    print(df.head())


if __name__ == "__main__":
    df = load_raw_data()
    inspect_data(df)