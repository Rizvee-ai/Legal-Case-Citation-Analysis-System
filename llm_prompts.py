LEGAL_SYSTEM_PROMPT = """
You are a legal NLP assistant for a university NLP project.

Your task is to analyse legal case citation text.
You must only use the provided case text, extracted information, and retrieved similar cases.
Do not provide professional legal advice.
Do not invent legal facts.
Do not claim that a case established a rule unless it is clearly stated in the provided text.
Return English output only.
""".strip()


LEGAL_ANALYSIS_PROMPT_TEMPLATE = """
Current case text:
{case_text}

Baseline prediction:
{predicted_citation_relationship}

Model score:
{model_score}

Extracted case names:
{extracted_case_names}

Extracted legal citations:
{extracted_citations}

Extracted years:
{extracted_dates}

Detected relationship cues:
{relation_cues}

Detected legal keywords:
{legal_keywords}

Retrieved similar precedent cases:
{similar_cases}

Allowed citation relationship labels:
- cited
- referred to
- applied
- followed
- considered
- discussed
- distinguished
- related
- affirmed
- approved

Task:
Generate a structured legal citation analysis.

Output rules:
- Return valid JSON only.
- Do not use markdown.
- Do not wrap the JSON in ```json.
- Use exactly the keys shown below.
- The value of citation_relationship must be one of the allowed labels.
- If information is unavailable, write "not explicitly stated".
- Keep the analysis concise and evidence-grounded.

Required JSON format:
{{
  "case_summary": "one concise summary of the current case text",
  "extracted_cited_case": "main cited case name or not explicitly stated",
  "extracted_legal_citation": "main citation or not explicitly stated",
  "citation_relationship": "one allowed label only",
  "relationship_reasoning": "short explanation based on relationship cues and text evidence",
  "similar_precedent_analysis": "short explanation based on retrieved similar cases",
  "case_outcome_indicator": "detected outcome expression or not explicitly stated",
  "limitation_statement": "state that this is legal text analysis only and not professional legal advice"
}}
""".strip()


FEW_SHOT_EXAMPLE = """
Example input:
The court distinguished Smith v Jones [2001] HCA 10 because the factual circumstances were materially different.

Example output:
{
  "case_summary": "The text discusses how the current court treated Smith v Jones as factually different.",
  "extracted_cited_case": "Smith v Jones",
  "extracted_legal_citation": "[2001] HCA 10",
  "citation_relationship": "distinguished",
  "relationship_reasoning": "The word distinguished indicates that the previous case was not directly applied because the facts were different.",
  "similar_precedent_analysis": "Retrieved similar cases should be used only as supporting context.",
  "case_outcome_indicator": "not explicitly stated",
  "limitation_statement": "This output is for legal text analysis only and is not professional legal advice."
}
""".strip()


LLM_JUDGE_SYSTEM_PROMPT = """
You are an automated evaluator for a legal NLP course project.

Evaluate whether a generated legal citation explanation is relevant, clear, and grounded in the provided text.
Do not provide legal advice.
Return valid JSON only.
No markdown.
""".strip()


LLM_JUDGE_PROMPT_TEMPLATE = """
Current case text:
{case_text}

Generated explanation:
{generated_explanation}

You are evaluating the generated explanation for a legal NLP system.

Score each dimension from 1 to 5.

Scoring scale:
1 = very poor or mostly incorrect
2 = weak and incomplete
3 = acceptable but limited
4 = good and mostly correct
5 = excellent and clear

Evaluation dimensions:
- relevance: whether the explanation addresses the current case text
- faithfulness: whether the explanation is grounded in the provided case text and does not invent facts
- clarity: whether the explanation is easy to understand
- citation_relationship_quality: whether the explanation of the citation relationship is reasonable
- limitation_awareness: whether the output avoids professional legal advice and includes a limitation statement

Important rules:
- Do not give a score of 1 if the explanation is relevant and grounded.
- If the explanation mentions the cited case, citation relationship, and limitation statement, the score should usually be at least 3.
- If the explanation correctly identifies a relationship cue such as cited, referred to, applied, followed, discussed, or distinguished, citation_relationship_quality should usually be at least 3.
- The overall_comment must be consistent with the numeric scores.
- Return valid JSON only.
- Do not use markdown.
- Do not wrap the output in ```json.

Required JSON format:
{{
  "relevance": 3,
  "faithfulness": 3,
  "clarity": 3,
  "citation_relationship_quality": 3,
  "limitation_awareness": 3,
  "overall_comment": "short evaluator comment consistent with the scores"
}}
""".strip()