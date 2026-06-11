# rag_evaluator.py
# Offline RAG Evaluation Framework

import pandas as pd
from difflib import SequenceMatcher

# ---------------------------
# Sample Dataset
# ---------------------------

data = [
    {
        "question": "What is AWS?",
        "context": "AWS is Amazon's cloud computing platform that provides on-demand services.",
        "answer": "AWS is Amazon's cloud computing platform."
    },
    {
        "question": "What is a REST API?",
        "context": "REST API allows communication between applications using HTTP methods.",
        "answer": "A REST API allows applications to communicate over HTTP."
    },
    {
        "question": "What is Machine Learning?",
        "context": "Machine learning is a subset of AI that learns patterns from data.",
        "answer": "Machine learning is a branch of AI that learns from data."
    }
]

df = pd.DataFrame(data)

# ---------------------------
# Metrics
# ---------------------------

def similarity_score(answer, context):
    return round(
        SequenceMatcher(
            None,
            answer.lower(),
            context.lower()
        ).ratio(),
        3
    )


def context_precision(answer, context):
    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())

    overlap = answer_words.intersection(context_words)

    if len(answer_words) == 0:
        return 0

    return round(len(overlap) / len(answer_words), 3)


def context_recall(answer, context):
    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())

    overlap = answer_words.intersection(context_words)

    if len(context_words) == 0:
        return 0

    return round(len(overlap) / len(context_words), 3)


def hallucination_risk(answer, context):

    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())

    extra_words = answer_words - context_words

    if len(extra_words) > 5:
        return "High"

    elif len(extra_words) > 2:
        return "Medium"

    return "Low"


# ---------------------------
# Evaluation
# ---------------------------

results = []

for _, row in df.iterrows():

    sim = similarity_score(
        row["answer"],
        row["context"]
    )

    precision = context_precision(
        row["answer"],
        row["context"]
    )

    recall = context_recall(
        row["answer"],
        row["context"]
    )

    hallucination = hallucination_risk(
        row["answer"],
        row["context"]
    )

    results.append({
        "Question": row["question"],
        "Similarity": sim,
        "Context Precision": precision,
        "Context Recall": recall,
        "Hallucination Risk": hallucination
    })

# ---------------------------
# Output
# ---------------------------

results_df = pd.DataFrame(results)

print("\n===== OFFLINE RAG EVALUATION =====\n")
print(results_df.to_string(index=False))

results_df.to_csv(
    "rag_results.csv",
    index=False
)

print("\n✅ Results saved to rag_results.csv")
