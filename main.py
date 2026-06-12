from pathlib import Path
from io import BytesIO
import importlib

import pandas as pd
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from predictor import analyze_single_case
from rag_generator import generate_english_explanation


APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
RESULT_DIR = BASE_DIR / "results"

BASELINE_BATCH_OUTPUT_PATH = RESULT_DIR / "baseline_batch_analysis_results.csv"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


app = FastAPI(
    title="Legal Case Citation Analysis System",
    description="A legal NLP system with baseline models and local LLM-based analysis.",
    version="2.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.mount("/results", StaticFiles(directory=str(RESULT_DIR)), name="results")


class CaseTextRequest(BaseModel):
    case_text: str
    top_k: int = 5


class LLMJudgeRequest(BaseModel):
    case_text: str
    generated_explanation: str
    top_k: int = 5


def build_baseline_analysis(case_text, top_k):
    analysis_result = analyze_single_case(
        case_text=case_text,
        top_k=top_k
    )

    explanation = generate_english_explanation(analysis_result)

    return {
        "input_case_text": case_text,
        "analysis_result": analysis_result,
        "rag_style_explanation": explanation
    }


def build_batch_output_row(index, row):
    case_text = str(row["case_text"])

    if len(case_text.strip()) < 30:
        return {
            "row_id": index,
            "case_id": row.get("case_id", ""),
            "case_title": row.get("case_title", ""),
            "predicted_citation_relationship": "invalid_input",
            "model_score": "",
            "extracted_case_names": "",
            "extracted_citations": "",
            "extracted_dates": "",
            "relation_cues": "",
            "legal_keywords": "",
            "top_similar_case": "",
            "top_similar_case_label": "",
            "top_similarity_score": ""
        }

    analysis_result = analyze_single_case(case_text, top_k=3)
    similar_cases = analysis_result["similar_cases"]

    return {
        "row_id": index,
        "case_id": row.get("case_id", ""),
        "case_title": row.get("case_title", ""),
        "predicted_citation_relationship": analysis_result["predicted_citation_relationship"],
        "model_score": analysis_result["model_score"],
        "extracted_case_names": "; ".join(analysis_result["extracted_case_names"]),
        "extracted_citations": "; ".join(analysis_result["extracted_citations"]),
        "extracted_dates": "; ".join(analysis_result["extracted_dates"]),
        "relation_cues": "; ".join(analysis_result["relation_cues"]),
        "legal_keywords": "; ".join(analysis_result["legal_keywords"]),
        "top_similar_case": similar_cases[0]["retrieved_case_title"] if similar_cases else "",
        "top_similar_case_label": similar_cases[0]["retrieved_case_outcome"] if similar_cases else "",
        "top_similarity_score": similar_cases[0]["similarity_score"] if similar_cases else ""
    }


def run_baseline_batch_analysis(file_content):
    df = pd.read_csv(BytesIO(file_content))

    if "case_text" not in df.columns:
        return {
            "error": "The uploaded CSV must contain a case_text column."
        }

    output_rows = []

    for index, row in df.iterrows():
        output_rows.append(build_batch_output_row(index, row))

    output_df = pd.DataFrame(output_rows)
    output_df.to_csv(BASELINE_BATCH_OUTPUT_PATH, index=False)

    return {
        "message": "Baseline batch analysis completed.",
        "rows_processed": len(output_df),
        "output_file": "baseline_batch_analysis_results.csv",
        "download_url": "http://127.0.0.1:8000/results/baseline_batch_analysis_results.csv",
        "preview": output_df.head(10).to_dict(orient="records")
    }


def build_baseline_dashboard():
    model_comparison_path = RESULT_DIR / "baseline_dashboard_model_comparison.csv"
    retrieval_summary_path = RESULT_DIR / "retrieval_summary.csv"

    model_comparison = pd.read_csv(model_comparison_path)
    retrieval_summary = pd.read_csv(retrieval_summary_path)

    return {
        "model_comparison": model_comparison.to_dict(orient="records"),
        "retrieval_summary": retrieval_summary.to_dict(orient="records"),
        "class_distribution_image": "http://127.0.0.1:8000/results/class_distribution.png",
        "model_comparison_chart": "http://127.0.0.1:8000/results/baseline_model_comparison_chart.png",
        "logistic_regression_confusion_matrix": "http://127.0.0.1:8000/results/confusion_matrix_logistic_regression.png",
        "svm_confusion_matrix": "http://127.0.0.1:8000/results/confusion_matrix_svm.png",
        "naive_bayes_confusion_matrix": "http://127.0.0.1:8000/results/confusion_matrix_naive_bayes.png"
    }


def llm_module_exists(module_name):
    return (APP_DIR / f"{module_name}.py").exists()


@app.get("/health")
def health_check():
    return {
        "status": "running",
        "system": "Legal Case Citation Analysis System",
        "routes": {
            "baseline_model": "/baseline",
            "llm_model": "/llm"
        }
    }


@app.get("/baseline/health")
def baseline_health_check():
    return {
        "status": "running",
        "model_type": "baseline_model",
        "default_classifier": "best_baseline_model.joblib"
    }


@app.post("/baseline/analyze")
def baseline_analyze_case(request: CaseTextRequest):
    if len(request.case_text.strip()) < 30:
        return {
            "error": "The input case text is too short. Please provide a meaningful legal case text."
        }

    return build_baseline_analysis(
        case_text=request.case_text,
        top_k=request.top_k
    )


@app.post("/baseline/batch-analyze")
async def baseline_batch_analyze(file: UploadFile = File(...)):
    content = await file.read()
    return run_baseline_batch_analysis(content)


@app.get("/baseline/dashboard")
def baseline_dashboard():
    return build_baseline_dashboard()


@app.get("/llm/health")
def llm_health_check():
    return {
        "status": "available" if llm_module_exists("llm_pipeline") else "not_configured",
        "model_type": "llm_model",
        "required_files": [
            "llm_engine.py",
            "llm_prompts.py",
            "llm_pipeline.py",
            "llm_judge.py"
        ]
    }


@app.post("/llm/analyze")
def llm_analyze_case(request: CaseTextRequest):
    if len(request.case_text.strip()) < 30:
        return {
            "error": "The input case text is too short. Please provide a meaningful legal case text."
        }

    if not llm_module_exists("llm_pipeline"):
        return {
            "error": "LLM pipeline is not configured. Please create llm_pipeline.py first."
        }

    llm_pipeline = importlib.import_module("llm_pipeline")

    return llm_pipeline.analyze_with_llm(
        case_text=request.case_text,
        top_k=request.top_k
    )


@app.post("/llm/judge")
def llm_judge_output(request: LLMJudgeRequest):
    if len(request.case_text.strip()) < 30:
        return {
            "error": "The input case text is too short. Please provide a meaningful legal case text."
        }

    if len(request.generated_explanation.strip()) < 30:
        return {
            "error": "The generated explanation is too short for evaluation."
        }

    if not llm_module_exists("llm_judge"):
        return {
            "error": "LLM judge module is not configured. Please create llm_judge.py first."
        }

    llm_judge = importlib.import_module("llm_judge")

    return llm_judge.judge_llm_output(
        case_text=request.case_text,
        generated_explanation=request.generated_explanation,
        top_k=request.top_k
    )


@app.post("/analyze")
def analyze_case_legacy(request: CaseTextRequest):
    return baseline_analyze_case(request)


@app.post("/batch-analyze")
async def batch_analyze_legacy(file: UploadFile = File(...)):
    return await baseline_batch_analyze(file)


@app.get("/dashboard")
def dashboard_legacy():
    return baseline_dashboard()