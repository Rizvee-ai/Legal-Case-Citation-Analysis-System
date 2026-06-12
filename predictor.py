from pathlib import Path
import json
import math

import joblib

from preprocessing import clean_text
from citation_extractor import (
    extract_case_names,
    extract_citations,
    extract_dates,
    extract_relation_cues,
    extract_legal_keywords
)
from retrieval import retrieve_similar_cases


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

BEST_MODEL_PATH = MODEL_DIR / "best_baseline_model.joblib"
RETRIEVAL_INDEX_PATH = MODEL_DIR / "retrieval_index.joblib"
SAMPLE_OUTPUT_PATH = RESULT_DIR / "single_case_analysis_sample.json"


def load_system_components():
    model = joblib.load(BEST_MODEL_PATH)
    retrieval_index = joblib.load(RETRIEVAL_INDEX_PATH)
    return model, retrieval_index


def get_prediction_score(model, clean_case_text):
    prediction = model.predict([clean_case_text])[0]

    if hasattr(model, "decision_function"):
        scores = model.decision_function([clean_case_text])[0]
        classes = model.classes_

        max_score = max(scores)
        exp_scores = [math.exp(score - max_score) for score in scores]
        total = sum(exp_scores)
        normalized_scores = [score / total for score in exp_scores]

        score_map = dict(zip(classes, normalized_scores))
        prediction_score = score_map[prediction]
    else:
        prediction_score = None

    return prediction, prediction_score


def analyze_single_case(case_text, top_k=5):
    model, retrieval_index = load_system_components()

    clean_case_text = clean_text(case_text)
    predicted_label, prediction_score = get_prediction_score(model, clean_case_text)

    similar_cases = retrieve_similar_cases(
        clean_case_text,
        retrieval_index,
        top_k=top_k
    )

    result = {
        "predicted_citation_relationship": predicted_label,
        "model_score": prediction_score,
        "extracted_case_names": extract_case_names(case_text),
        "extracted_citations": extract_citations(case_text),
        "extracted_dates": extract_dates(case_text),
        "relation_cues": extract_relation_cues(case_text),
        "legal_keywords": extract_legal_keywords(case_text),
        "similar_cases": similar_cases
    }

    return result


def save_sample_analysis():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    sample_text = """
    The court referred to Australian Broadcasting Tribunal v Bond [1990] HCA 33.
    The earlier principle was applied when considering whether the decision maker had made a legal error.
    The court followed the reasoning in the previous authority and dismissed the appeal.
    """

    result = analyze_single_case(sample_text, top_k=5)

    with open(SAMPLE_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("Single case analysis saved:")
    print(SAMPLE_OUTPUT_PATH)

    print("\nAnalysis result:")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    save_sample_analysis()