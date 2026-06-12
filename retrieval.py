from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

INDEX_PATH = MODEL_DIR / "retrieval_index.joblib"
SIMILAR_CASES_PATH = RESULT_DIR / "similar_cases.csv"
RETRIEVAL_EVAL_PATH = RESULT_DIR / "retrieval_evaluation.csv"

TOP_K = 5


def build_retrieval_index():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    train_df = train_df.reset_index(drop=True)

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english"
    )

    corpus_matrix = vectorizer.fit_transform(train_df["case_text_clean"])

    index_data = {
        "vectorizer": vectorizer,
        "corpus_matrix": corpus_matrix,
        "case_ids": train_df["case_id"].tolist(),
        "case_titles": train_df["case_title"].tolist(),
        "case_outcomes": train_df["case_outcome"].tolist(),
        "case_texts": train_df["case_text_clean"].tolist()
    }

    joblib.dump(index_data, INDEX_PATH)

    print("Retrieval index saved:")
    print(INDEX_PATH)

    return index_data


def load_retrieval_index():
    index_data = joblib.load(INDEX_PATH)
    return index_data


def retrieve_similar_cases(query_text, index_data, top_k=TOP_K):
    vectorizer = index_data["vectorizer"]
    corpus_matrix = index_data["corpus_matrix"]

    query_vector = vectorizer.transform([query_text])
    scores = (query_vector @ corpus_matrix.T).toarray().ravel()

    top_indices = np.argsort(scores)[-top_k:][::-1]

    results = []

    for rank, corpus_index in enumerate(top_indices, start=1):
        results.append({
            "rank": rank,
            "retrieved_case_id": index_data["case_ids"][corpus_index],
            "retrieved_case_title": index_data["case_titles"][corpus_index],
            "retrieved_case_outcome": index_data["case_outcomes"][corpus_index],
            "similarity_score": scores[corpus_index]
        })

    return results


def run_retrieval():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    index_data = build_retrieval_index()

    test_df = pd.read_csv(TEST_PATH)
    test_df = test_df.reset_index(drop=True)

    similar_rows = []
    evaluation_rows = []

    for _, row in test_df.iterrows():
        query_case_id = row["case_id"]
        query_title = row["case_title"]
        query_outcome = row["case_outcome"]
        query_text = row["case_text_clean"]

        retrieved_cases = retrieve_similar_cases(query_text, index_data, TOP_K)

        retrieved_outcomes = []

        for item in retrieved_cases:
            retrieved_outcomes.append(item["retrieved_case_outcome"])

            similar_rows.append({
                "query_case_id": query_case_id,
                "query_case_title": query_title,
                "true_case_outcome": query_outcome,
                "rank": item["rank"],
                "retrieved_case_id": item["retrieved_case_id"],
                "retrieved_case_title": item["retrieved_case_title"],
                "retrieved_case_outcome": item["retrieved_case_outcome"],
                "similarity_score": item["similarity_score"]
            })

        top_1_same = int(retrieved_outcomes[0] == query_outcome)
        top_3_contains_same = int(query_outcome in retrieved_outcomes[:3])
        top_5_contains_same = int(query_outcome in retrieved_outcomes[:5])

        evaluation_rows.append({
            "query_case_id": query_case_id,
            "true_case_outcome": query_outcome,
            "top_1_same_outcome": top_1_same,
            "top_3_contains_same_outcome": top_3_contains_same,
            "top_5_contains_same_outcome": top_5_contains_same
        })

    similar_df = pd.DataFrame(similar_rows)
    evaluation_df = pd.DataFrame(evaluation_rows)

    similar_df.to_csv(SIMILAR_CASES_PATH, index=False)
    evaluation_df.to_csv(RETRIEVAL_EVAL_PATH, index=False)

    print("Similar cases saved:")
    print(SIMILAR_CASES_PATH)

    print("\nRetrieval evaluation saved:")
    print(RETRIEVAL_EVAL_PATH)

    print("\nRetrieval evaluation summary:")
    print("Top-1 same outcome ratio:", evaluation_df["top_1_same_outcome"].mean())
    print("Top-3 contains same outcome ratio:", evaluation_df["top_3_contains_same_outcome"].mean())
    print("Top-5 contains same outcome ratio:", evaluation_df["top_5_contains_same_outcome"].mean())

    print("\nSample similar cases:")
    print(similar_df.head(10))


if __name__ == "__main__":
    run_retrieval()