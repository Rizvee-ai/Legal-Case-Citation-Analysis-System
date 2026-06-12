from pathlib import Path
import json

from predictor import analyze_single_case


BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = BASE_DIR / "results"

SAMPLE_JSON_PATH = RESULT_DIR / "rag_case_analysis_sample.json"
SAMPLE_TXT_PATH = RESULT_DIR / "rag_case_analysis_sample.txt"


LABEL_EXPLANATIONS = {
    "cited": "The current case cites or mentions a previous case.",
    "referred to": "The current case refers to a previous case as supporting or contextual material.",
    "applied": "The current case applies a legal principle or reasoning from a previous case.",
    "followed": "The current case follows the reasoning or decision pattern of a previous case.",
    "considered": "The current case considers a previous case without necessarily applying it directly.",
    "discussed": "The current case discusses or analyses a previous case.",
    "distinguished": "The current case distinguishes a previous case because the facts or legal issues are different.",
    "related": "The current case is related to a previous case in terms of topic, issue, or legal context.",
    "affirmed": "The current case affirms or maintains a previous legal decision.",
    "approved": "The current case approves the reasoning or principle from a previous case."
}


def build_retrieval_context(similar_cases):
    context_lines = []

    for item in similar_cases:
        line = (
            f"Similar Case {item['rank']}: "
            f"{item['retrieved_case_title']}; "
            f"relationship label: {item['retrieved_case_outcome']}; "
            f"similarity score: {item['similarity_score']:.4f}"
        )
        context_lines.append(line)

    return "\n".join(context_lines)


def build_rag_prompt(case_text, analysis_result):
    similar_context = build_retrieval_context(analysis_result["similar_cases"])

    prompt = f"""
You are a legal NLP analysis assistant. Generate a concise case analysis based only on the current case text, model prediction, extracted information, and retrieved similar cases.
Do not provide professional legal advice.

Current case text:
{case_text}

Predicted citation relationship:
{analysis_result["predicted_citation_relationship"]}

Extracted case names:
{", ".join(analysis_result["extracted_case_names"])}

Extracted legal citations:
{", ".join(analysis_result["extracted_citations"])}

Extracted years:
{", ".join(analysis_result["extracted_dates"])}

Detected relationship cues:
{", ".join(analysis_result["relation_cues"])}

Detected legal keywords:
{", ".join(analysis_result["legal_keywords"])}

Retrieved similar cases:
{similar_context}

Return the output with the following sections:
1. Case Summary
2. Extracted Cited Case
3. Predicted Citation Relationship
4. Similar Precedent Cases
5. Short Analysis
6. Limitation Statement
"""
    return prompt.strip()


def generate_english_explanation(analysis_result):
    label = analysis_result["predicted_citation_relationship"]
    label_reason = LABEL_EXPLANATIONS.get(
        label,
        "The system predicts that the current case has a citation relationship with a previous case."
    )

    case_names = analysis_result["extracted_case_names"]
    citations = analysis_result["extracted_citations"]
    relation_cues = analysis_result["relation_cues"]
    legal_keywords = analysis_result["legal_keywords"]
    similar_cases = analysis_result["similar_cases"]

    cited_case_text = ", ".join(case_names) if case_names else "No explicit case name extracted"
    citation_text = ", ".join(citations) if citations else "No explicit legal citation extracted"
    cue_text = ", ".join(relation_cues) if relation_cues else "No clear relationship cue detected"
    keyword_text = ", ".join(legal_keywords[:8]) if legal_keywords else "No clear legal keyword detected"

    similar_case_lines = []
    for item in similar_cases[:3]:
        similar_case_lines.append(
            f"{item['rank']}. {item['retrieved_case_title']} "
            f"(label: {item['retrieved_case_outcome']}, "
            f"similarity: {item['similarity_score']:.4f})"
        )

    similar_case_text = "\n".join(similar_case_lines)

    explanation = f"""
Case Summary:
The system identifies legal citations, case names, relationship cues, and legal keywords from the current case text, then combines them with retrieved similar cases for citation relationship analysis.

Extracted Cited Case:
{cited_case_text}

Extracted Legal Citation:
{citation_text}

Predicted Citation Relationship:
{label}

Reasoning Basis:
{label_reason}
Detected relationship cues: {cue_text}.
Detected legal keywords: {keyword_text}.

Similar Precedent Cases:
{similar_case_text}

Short Analysis:
The current case has textual and legal similarity with the retrieved historical cases. The system predicts the citation relationship as "{label}". This prediction is supported by the classification model, extracted citation cues, legal keywords, and retrieval results.

Limitation Statement:
This output is intended only for legal text analysis and course project demonstration. It is not professional legal advice. The prediction may be affected by class imbalance, long legal text structure, retrieval quality, and model limitations.
"""
    return explanation.strip()


def run_rag_generation():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    sample_text = """
    The court referred to Australian Broadcasting Tribunal v Bond [1990] HCA 33.
    The earlier principle was applied when considering whether the decision maker had made a legal error.
    The court followed the reasoning in the previous authority and dismissed the appeal.
    """

    analysis_result = analyze_single_case(sample_text, top_k=5)
    rag_prompt = build_rag_prompt(sample_text, analysis_result)
    english_explanation = generate_english_explanation(analysis_result)

    output = {
        "input_case_text": sample_text.strip(),
        "analysis_result": analysis_result,
        "rag_prompt": rag_prompt,
        "english_explanation": english_explanation
    }

    with open(SAMPLE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    with open(SAMPLE_TXT_PATH, "w", encoding="utf-8") as f:
        f.write(english_explanation)

    print("RAG analysis JSON saved:")
    print(SAMPLE_JSON_PATH)

    print("\nRAG analysis text saved:")
    print(SAMPLE_TXT_PATH)

    print("\nEnglish explanation:")
    print(english_explanation)


if __name__ == "__main__":
    run_rag_generation()