# rag_evaluator.py
# Day 5 – RAG Evaluation using RAGAS

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
)
import pandas as pd

# ── Sample RAG Data ───────────────────────────────────────────────────────────
# In real projects this comes from your RAG pipeline output
# Format: question, answer, contexts (retrieved docs), ground_truth

data = {
    "question": [
        "What is the capital of France?",
        "How does photosynthesis work?",
        "What is gradient descent?",
    ],

    # What the RAG system answered
    "answer": [
        "The capital of France is Paris.",
        "Photosynthesis is the process by which plants convert sunlight into food using chlorophyll.",
        "Gradient descent is an optimization algorithm that minimizes a loss function by iteratively moving in the direction of steepest descent.",
    ],

    # What was retrieved from your knowledge base (list of strings per question)
    "contexts": [
        ["France is a country in Western Europe. Its capital city is Paris, which is also its largest city."],
        ["Plants use sunlight, water, and carbon dioxide to produce glucose and oxygen through a process called photosynthesis. Chlorophyll in leaves captures sunlight."],
        ["Gradient descent is used in machine learning to minimize loss functions. It updates model weights by moving opposite to the gradient direction."],
    ],

    # Ideal reference answer (ground truth)
    "ground_truth": [
        "Paris is the capital of France.",
        "Photosynthesis converts sunlight, water, and CO2 into glucose and oxygen using chlorophyll.",
        "Gradient descent minimizes a loss function by iteratively updating parameters in the direction of the negative gradient.",
    ],
}

# ── Build Dataset ─────────────────────────────────────────────────────────────
dataset = Dataset.from_dict(data)

# ── Run RAGAS Evaluation ──────────────────────────────────────────────────────
print("⏳ Running RAGAS evaluation...\n")

results = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
    ],
)

# ── Print Results ─────────────────────────────────────────────────────────────
print("===== RAG EVALUATION RESULTS =====\n")
df = results.to_pandas()
print(df[["question", "faithfulness", "answer_relevancy", "context_precision"]].to_string(index=False))

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n===== AVERAGE SCORES =====\n")
print(f"Faithfulness      : {df['faithfulness'].mean():.3f}")
print(f"Answer Relevancy  : {df['answer_relevancy'].mean():.3f}")
print(f"Context Precision : {df['context_precision'].mean():.3f}")

# ── Flag weak responses ───────────────────────────────────────────────────────
print("\n===== FLAGGED RESPONSES =====\n")
flagged = df[
    (df["faithfulness"] < 0.7) |
    (df["answer_relevancy"] < 0.7) |
    (df["context_precision"] < 0.7)
]

if flagged.empty:
    print("✅ All responses passed quality threshold.")
else:
    for _, row in flagged.iterrows():
        print(f"⚠️  Question : {row['question']}")
        print(f"   Faithfulness      : {row['faithfulness']:.3f}")
        print(f"   Answer Relevancy  : {row['answer_relevancy']:.3f}")
        print(f"   Context Precision : {row['context_precision']:.3f}")
        print()

df.to_csv("rag_results.csv", index=False)
print("✅ Saved to rag_results.csv")
