"""LLM-as-judge evaluation for the InsightForge assistant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from insightforge.config import OPENAI_API_KEY, OPENAI_MODEL

# Pre-built evaluation set of BI questions with reference answers
EVAL_QA_PAIRS: List[Dict[str, str]] = [
    {
        "question": "What are the total sales across all data?",
        "answer": "Total sales across all data is $1,383,220.00.",
    },
    {
        "question": "What is the average sale per transaction?",
        "answer": "The average sale per transaction is approximately $553.29.",
    },
    {
        "question": "Which region has the highest total sales?",
        "answer": "The West region has the highest total sales at $361,383.00.",
    },
    {
        "question": "How do sales trend over time on a monthly basis?",
        "answer": "Monthly sales fluctuate between roughly $13,000 and $20,000, trending from January 2022 onward with periodic peaks and valleys.",
    },
    {
        "question": "What is the gender distribution of customers?",
        "answer": "Approximately 50.2% of customers are Female and 49.8% are Male.",
    },
    {
        "question": "Which product has the highest total sales?",
        "answer": "Widget A has the highest total sales at $375,235.00.",
    },
    {
        "question": "What is the average customer satisfaction score?",
        "answer": "The average customer satisfaction score is approximately 3.03.",
    },
    {
        "question": "How do sales compare between the North and South regions?",
        "answer": "The North region had total sales of $353,025.00 and the South region had $348,516.00, making North slightly higher by about $4,509.00.",
    },
    {
        "question": "What are the median and standard deviation of sales?",
        "answer": "The median sale value is $552.50 and the standard deviation of sales is approximately $260.10.",
    },
    {
        "question": "What age groups generate the most revenue?",
        "answer": "Revenue by age group can be determined from the age-group sales breakdown, with each group contributing varying totals.",
    },
]


_GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a teacher grading a quiz. For each question you will be "
            "given the QUESTION, a REFERENCE ANSWER, and a STUDENT ANSWER.\n\n"
            "Grade the STUDENT ANSWER as CORRECT if it substantially agrees "
            "with the REFERENCE ANSWER in factual content (exact wording is "
            "not required). Grade it as INCORRECT if it contradicts the "
            "reference or omits the key facts.\n\n"
            "Respond with ONLY the single word CORRECT or INCORRECT.",
        ),
        (
            "human",
            "QUESTION: {question}\n"
            "REFERENCE ANSWER: {reference}\n"
            "STUDENT ANSWER: {prediction}",
        ),
    ]
)


def run_evaluation(
    chain: Any,
    qa_pairs: List[Dict[str, str]] | None = None,
) -> List[Dict[str, Any]]:
    """Run LLM-as-judge evaluation over the evaluation set.

    Returns a list of dicts with question, reference, prediction, and grade.
    """
    if qa_pairs is None:
        qa_pairs = EVAL_QA_PAIRS

    llm = ChatOpenAI(
        api_key=OPENAI_API_KEY,
        model=OPENAI_MODEL,
        temperature=0.0,
    )
    grader = _GRADE_PROMPT | llm

    results = []
    for pair in qa_pairs:
        prediction = chain.invoke(
            {
                "question": pair["question"],
                "chat_history": [],
            }
        )

        grade_response = grader.invoke(
            {
                "question": pair["question"],
                "reference": pair["answer"],
                "prediction": prediction,
            }
        )
        grade = grade_response.content.strip().upper()

        results.append(
            {
                "question": pair["question"],
                "reference": pair["answer"],
                "prediction": prediction,
                "grade": grade,
            }
        )

    return results


def save_evaluation(results: List[Dict[str, Any]], path: Path) -> None:
    """Persist evaluation results to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
