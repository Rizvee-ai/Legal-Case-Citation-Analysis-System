from pathlib import Path
import json
import re

from predictor import analyze_single_case
from rag_generator import generate_english_explanation
from llm_engine import generate_llm_response, MODEL_ID
from llm_prompts import (
    LEGAL_SYSTEM_PROMPT,
    LEGAL_ANALYSIS_PROMPT_TEMPLATE,
    FEW_SHOT_EXAMPLE
)


BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = BASE_DIR / "results"

LLM_ANALYSIS_SAMPLE_PATH = RESULT_DIR / "llm_case_analysis_sample.json"


def format_list_for_prompt(items):
    if not items:
        return "not explicitly stated"

    return ", ".join(str(item) for item in items)


def format_similar_cases_for_prompt(similar_cases):
    if not similar_cases:
        return "No similar cases retrieved."

    lines = []

    for item in similar_cases:
        line = (
            f"Rank {item['rank']}: "
            f"{item['retrieved_case_title']} | "
            f"label: {item['retrieved_case_outcome']} | "
            f"similarity: {item['similarity_score']:.4f}"
        )
        lines.append(line)

    return "\n".join(lines)


def build_llm_user_prompt(case_text, analysis_result):
    similar_cases_text = format_similar_cases_for_prompt(
        analysis_result["similar_cases"]
    )

    prompt = LEGAL_ANALYSIS_PROMPT_TEMPLATE.format(
        case_text=case_text,
        predicted_citation_relationship=analysis_result["predicted_citation_relationship"],
        model_score=analysis_result["model_score"],
        extracted_case_names=format_list_for_prompt(analysis_result["extracted_case_names"]),
        extracted_citations=format_list_for_prompt(analysis_result["extracted_citations"]),
        extracted_dates=format_list_for_prompt(analysis_result["extracted_dates"]),
        relation_cues=format_list_for_prompt(analysis_result["relation_cues"]),
        legal_keywords=format_list_for_prompt(analysis_result["legal_keywords"]),
        similar_cases=similar_cases_text
    )

    prompt = FEW_SHOT_EXAMPLE + "\n\n" + prompt

    return prompt


def remove_markdown_json_fence(text):
    text = text.strip()

    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    return text.strip()


def extract_json_text(text):
    text = remove_markdown_json_fence(text)

    if text.startswith("{") and text.endswith("}"):
        return text

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)

    if match:
        return match.group(0).strip()

    return ""


def parse_llm_json(raw_output):
    json_text = extract_json_text(raw_output)

    if not json_text:
        return {
            "parsed": False,
            "data": {
                "case_summary": raw_output,
                "extracted_cited_case": "not explicitly stated",
                "extracted_legal_citation": "not explicitly stated",
                "citation_relationship": "not explicitly stated",
                "relationship_reasoning": "The model output could not be parsed as structured JSON.",
                "similar_precedent_analysis": "not explicitly stated",
                "case_outcome_indicator": "not explicitly stated",
                "limitation_statement": "This output is for legal text analysis only and is not professional legal advice."
            }
        }

    try:
        data = json.loads(json_text)
        return {
            "parsed": True,
            "data": data
        }
    except json.JSONDecodeError:
        return {
            "parsed": False,
            "data": {
                "case_summary": raw_output,
                "extracted_cited_case": "not explicitly stated",
                "extracted_legal_citation": "not explicitly stated",
                "citation_relationship": "not explicitly stated",
                "relationship_reasoning": "The extracted JSON text was invalid.",
                "similar_precedent_analysis": "not explicitly stated",
                "case_outcome_indicator": "not explicitly stated",
                "limitation_statement": "This output is for legal text analysis only and is not professional legal advice."
            }
        }


def normalize_llm_result(parsed_result, analysis_result):
    data = parsed_result["data"]

    allowed_labels = [
        "cited",
        "referred to",
        "applied",
        "followed",
        "considered",
        "discussed",
        "distinguished",
        "related",
        "affirmed",
        "approved"
    ]

    label = str(data.get("citation_relationship", "")).strip().lower()

    if label not in allowed_labels:
        data["citation_relationship"] = analysis_result["predicted_citation_relationship"]

    if not data.get("limitation_statement"):
        data["limitation_statement"] = (
            "This output is for legal text analysis only and is not professional legal advice."
        )

    required_keys = [
        "case_summary",
        "extracted_cited_case",
        "extracted_legal_citation",
        "citation_relationship",
        "relationship_reasoning",
        "similar_precedent_analysis",
        "case_outcome_indicator",
        "limitation_statement"
    ]

    for key in required_keys:
        if key not in data or data[key] is None or str(data[key]).strip() == "":
            data[key] = "not explicitly stated"

    return data


def analyze_with_llm(case_text, top_k=5):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    analysis_result = analyze_single_case(
        case_text=case_text,
        top_k=top_k
    )

    baseline_explanation = generate_english_explanation(analysis_result)

    baseline_analysis_result = {
        "input_case_text": case_text,
        "analysis_result": analysis_result,
        "rag_style_explanation": baseline_explanation
    }

    user_prompt = build_llm_user_prompt(
        case_text=case_text,
        analysis_result=analysis_result
    )

    raw_llm_output = generate_llm_response(
        system_prompt=LEGAL_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        gen_config={
            "max_new_tokens": 512,
            "do_sample": False,
            "repetition_penalty": 1.08,
            "num_beams": 1
        }
    )

    parsed_result = parse_llm_json(raw_llm_output)
    normalized_result = normalize_llm_result(
        parsed_result=parsed_result,
        analysis_result=analysis_result
    )

    output = {
        "model": MODEL_ID,
        "task": "local_llm_legal_case_citation_analysis",
        "baseline_analysis_result": baseline_analysis_result,
        "retrieved_context": analysis_result["similar_cases"],
        "llm_generated_result": normalized_result,
        "raw_llm_output": raw_llm_output,
        "json_parse_status": parsed_result["parsed"]
    }

    with open(LLM_ANALYSIS_SAMPLE_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return output


def run_sample_llm_analysis():
    sample_text = """
    The court referred to Australian Broadcasting Tribunal v Bond [1990] HCA 33 when considering the scope of judicial review.
    The earlier authority was discussed because it explained the distinction between an error of law and an error of fact.
    However, the court distinguished the present case from Bond because the decision maker in the current matter relied on different statutory powers and a different evidentiary record.
    After reviewing the relevant authorities, the court concluded that the previous decision was useful for context but was not directly applied to the present facts.
    """

    result = analyze_with_llm(
        case_text=sample_text,
        top_k=5
    )

    print("LLM analysis result saved:")
    print(LLM_ANALYSIS_SAMPLE_PATH)

    print("\nLLM generated result:")
    print(json.dumps(result["llm_generated_result"], indent=2, ensure_ascii=False))

    print("\nRaw LLM output:")
    print(result["raw_llm_output"])


if __name__ == "__main__":
    run_sample_llm_analysis()