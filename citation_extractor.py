from pathlib import Path
import re

import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"

TEST_PATH = DATA_DIR / "test.csv"
OUTPUT_PATH = RESULT_DIR / "citation_extraction_results.csv"

TEXT_LIMIT = 3000
TOP_KEY_PHRASES = 8


RELATION_CUES = {
    "cited": ["cited", "citation", "citing"],
    "referred to": ["referred to", "reference", "referred"],
    "applied": ["applied", "apply", "application"],
    "followed": ["followed", "following"],
    "considered": ["considered", "consideration"],
    "discussed": ["discussed", "discussion"],
    "distinguished": ["distinguished", "distinguish"],
    "approved": ["approved", "approval"],
    "affirmed": ["affirmed", "affirm"],
    "related": ["related", "relevant"]
}


LEGAL_KEYWORDS = [
    "court", "judge", "appeal", "appellant", "respondent", "plaintiff",
    "defendant", "evidence", "liability", "damages", "contract",
    "negligence", "duty", "breach", "claim", "decision", "judgment",
    "principle", "precedent", "reasoning", "application", "statute",
    "section", "order", "dismissed", "allowed", "granted", "refused"
]


def extract_case_names(text):
    pattern = r"\b[A-Z][A-Za-z&.'’\-]+(?:\s+[A-Z][A-Za-z&.'’\-]+){0,5}\s+v\.?\s+[A-Z][A-Za-z&.'’\-]+(?:\s+[A-Z][A-Za-z&.'’\-]+){0,5}\b"
    matches = re.findall(pattern, text)
    return sorted(set(matches))


def extract_citations(text):
    patterns = [
        r"\[\d{4}\]\s+[A-Z][A-Za-z0-9\s.()\-]*\s+\d+",
        r"\(\d{4}\)\s+\d+\s+[A-Z][A-Za-z0-9\s.()\-]*\s+\d+",
        r"\b\d{4}\s+[A-Z][A-Za-z0-9\s.()\-]*\s+\d+\b"
    ]

    results = []
    for pattern in patterns:
        results.extend(re.findall(pattern, text))

    results = [item.strip() for item in results]
    return sorted(set(results))


def extract_dates(text):
    years = re.findall(r"\b(18|19|20)\d{2}\b", text)
    full_years = re.findall(r"\b(?:18|19|20)\d{2}\b", text)
    return sorted(set(full_years))


def extract_relation_cues(text):
    text_lower = text.lower()
    found = []

    for relation, cues in RELATION_CUES.items():
        for cue in cues:
            if cue in text_lower:
                found.append(relation)

    return sorted(set(found))


def extract_legal_keywords(text):
    text_lower = text.lower()
    found = []

    for keyword in LEGAL_KEYWORDS:
        if keyword in text_lower:
            found.append(keyword)

    return sorted(set(found))


def build_key_phrase_map(df):
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2
    )

    matrix = vectorizer.fit_transform(df["case_text_clean"])
    feature_names = vectorizer.get_feature_names_out()

    phrase_map = {}

    for row_index, case_id in enumerate(df["case_id"]):
        row = matrix[row_index]
        scores = row.toarray().ravel()
        top_indices = scores.argsort()[-TOP_KEY_PHRASES:][::-1]
        phrases = [feature_names[index] for index in top_indices if scores[index] > 0]
        phrase_map[case_id] = phrases

    return phrase_map


def extract_spacy_entities(nlp, texts):
    entity_rows = []

    for doc in nlp.pipe(texts, batch_size=32):
        entities = []

        for ent in doc.ents:
            if ent.label_ in ["PERSON", "ORG", "GPE", "DATE", "NORP", "LAW"]:
                entities.append(f"{ent.text} ({ent.label_})")

        entity_rows.append(sorted(set(entities))[:15])

    return entity_rows


def run_extraction():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(TEST_PATH)
    df = df.reset_index(drop=True)

    phrase_map = build_key_phrase_map(df)

    nlp = spacy.load("en_core_web_sm")
    limited_texts = df["case_text"].fillna("").astype(str).str.slice(0, TEXT_LIMIT).tolist()
    entity_rows = extract_spacy_entities(nlp, limited_texts)

    output_rows = []

    for index, row in df.iterrows():
        text = str(row["case_text"])
        case_id = row["case_id"]

        output_rows.append({
            "case_id": case_id,
            "case_title": row["case_title"],
            "true_citation_relationship": row["case_outcome"],
            "extracted_case_names": "; ".join(extract_case_names(text)),
            "extracted_citations": "; ".join(extract_citations(text)),
            "extracted_dates": "; ".join(extract_dates(text)),
            "relation_cues": "; ".join(extract_relation_cues(text)),
            "legal_keywords": "; ".join(extract_legal_keywords(text)),
            "spacy_entities": "; ".join(entity_rows[index]),
            "top_key_phrases": "; ".join(phrase_map[case_id])
        })

    output_df = pd.DataFrame(output_rows)
    output_df.to_csv(OUTPUT_PATH, index=False)

    print("Citation extraction results saved:")
    print(OUTPUT_PATH)

    print("\nRows:")
    print(output_df.shape[0])

    print("\nNon-empty extracted case names:")
    print((output_df["extracted_case_names"] != "").sum())

    print("\nNon-empty extracted citations:")
    print((output_df["extracted_citations"] != "").sum())

    print("\nNon-empty relation cues:")
    print((output_df["relation_cues"] != "").sum())

    print("\nSample output:")
    print(output_df.head())


if __name__ == "__main__":
    run_extraction()