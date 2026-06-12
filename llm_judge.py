from pathlib import Path
import json
import re

from predictor import analyze_single_case
from llm_engine import generate_llm_response, MODEL_ID
from llm_prompts import (
    LLM_JUDGE_SYSTEM_PROMPT,
    LLM_JUDGE_PROMPT_TEMPLATE
)


BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = BASE_DIR / "results"

LLM_JUDGE_SAMPLE_PATH = RESULT_DIR / "llm_judge_sample.json"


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


def parse_judge_json(raw_output):
    json_text = extract_json_text(raw_output)

    if not json_text:
        return {
            "parsed": False,
            "data": {
                "relevance": 3,
                "faithfulness": 3,
                "clarity": 3,
                "citation_relationship_quality": 3,
                "limitation_awareness": 3,
                "overall_comment": "The judge output could not be parsed as JSON."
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
                "relevance": 3,
                "faithfulness": 3,
                "clarity": 3,
                "citation_relationship_quality": 3,
                "limitation_awareness": 3,
                "overall_comment": "The extracted JSON text was invalid."
            }
        }


def clamp_score(value):
    try:
        score = int(value)
    except (TypeError, ValueError):
        return 3

    if score < 1:
        return 1

    if score > 5:
        return 5

    return score


def normalize_judge_result(parsed_result):
    data = parsed_result["data"]

    required_score_keys = [
        "relevance",
        "faithfulness",
        "clarity",
        "citation_relationship_quality",
        "limitation_awareness"
    ]

    for key in required_score_keys:
        data[key] = clamp_score(data.get(key, 3))

    if not data.get("overall_comment"):
        data["overall_comment"] = "The generated explanation was evaluated using the local LLM judge."

    return data


def judge_llm_output(case_text, generated_explanation, top_k=5):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    analysis_result = analyze_single_case(
        case_text=case_text,
        top_k=top_k
    )

    judge_prompt = LLM_JUDGE_PROMPT_TEMPLATE.format(
        case_text=case_text,
        generated_explanation=generated_explanation
    )

    raw_judge_output = generate_llm_response(
        system_prompt=LLM_JUDGE_SYSTEM_PROMPT,
        user_prompt=judge_prompt,
        gen_config={
            "max_new_tokens": 256,
            "do_sample": False,
            "repetition_penalty": 1.05,
            "num_beams": 1
        }
    )

    parsed_result = parse_judge_json(raw_judge_output)
    normalized_result = normalize_judge_result(parsed_result)

    output = {
        "model": MODEL_ID,
        "task": "llm_as_a_judge_evaluation",
        "baseline_prediction": analysis_result["predicted_citation_relationship"],
        "judge_result": normalized_result,
        "raw_judge_output": raw_judge_output,
        "json_parse_status": parsed_result["parsed"]
    }

    with open(LLM_JUDGE_SAMPLE_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return output


def run_sample_judge():
    sample_text = """
    The court referred to Australian Broadcasting Tribunal v Bond [1990] HCA 33 when considering the scope of judicial review.
    The earlier authority was discussed because it explained the distinction between an error of law and an error of fact.
    However, the court distinguished the present case from Bond because the decision maker in the current matter relied on different statutory powers and a different evidentiary record.
    After reviewing the relevant authorities, the court concluded that the previous decision was useful for context but was not directly applied to the present facts.
    """

    sample_explanation = """
    The text refers to Australian Broadcasting Tribunal v Bond [1990] HCA 33 and discusses its relevance to judicial review.
    The citation relationship is best classified as distinguished because the current court identifies factual and statutory differences from the earlier case.
    The explanation is based on the relationship cue distinguished and should be treated as legal text analysis only, not legal advice.
    """

    result = judge_llm_output(
        case_text=sample_text,
        generated_explanation=sample_explanation,
        top_k=5
    )

    print("LLM judge result saved:")
    print(LLM_JUDGE_SAMPLE_PATH)

    print("\nJudge result:")
    print(json.dumps(result["judge_result"], indent=2, ensure_ascii=False))

    print("\nRaw judge output:")
    print(result["raw_judge_output"])


if __name__ == "__main__":
    run_sample_judge()