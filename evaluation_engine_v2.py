# evaluation_engine_v2.py
# Day 2 – BERTScore + Hallucination Detection

import pandas as pd
from bert_score import score as bert_score

# ── Sample Data ───────────────────────────────────────────────────────────────
prompts = [
    "What is machine learning?",
    "Explain REST API in simple terms.",
    "What is a neural network?",
]

# Ground truth (ideal / reference answers)
reference_answers = [
    "Machine learning is a subset of artificial intelligence where systems learn from data to improve performance.",
    "A REST API allows applications to communicate using HTTP methods like GET and POST over the internet.",
    "A neural network is a computational model inspired by the human brain, used to recognize patterns and make decisions.",
]

# Model responses to evaluate
model_a_responses = [
    "Machine learning is a subset of AI where computers learn from data to make decisions.",
    "A REST API is a way for applications to communicate over the internet using HTTP requests.",
    "A neural network is a system of algorithms modeled after the human brain to recognize patterns.",
]

model_b_responses = [
    "Machine learning means machines can learn.",
    "REST API is a kind of API. It is used in web development.",
    "Neural networks are used in deep learning and AI stuff.",
]

# ── BERTScore Evaluation ──────────────────────────────────────────────────────
def get_bert_scores(responses, references):
    P, R, F1 = bert_score(responses, references, lang="en", verbose=False)
    return [round(f.item(), 3) for f in F1]

print("⏳ Computing BERTScores (first run downloads a model, ~1 min)...\n")
scores_a = get_bert_scores(model_a_responses, reference_answers)
scores_b = get_bert_scores(model_b_responses, reference_answers)

# ── Hallucination Check ───────────────────────────────────────────────────────
# Simple keyword-overlap method (Day 2 version)
# Real-world uses NLI models — you'll learn that in Phase 4

def hallucination_risk(response: str, reference: str) -> str:
    ref_words = set(reference.lower().split())
    res_words = set(response.lower().split())
    overlap = len(ref_words & res_words) / len(ref_words)

    if overlap >= 0.35:
        return "Low"
    elif overlap >= 0.15:
        return "Medium"
    else:
        return "High"

# ── Build Results Table ───────────────────────────────────────────────────────
rows = []
for i, prompt in enumerate(prompts):
    winner = "Model A" if scores_a[i] >= scores_b[i] else "Model B"
    rows.append({
        "Prompt": prompt,
        "Model A BERTScore": scores_a[i],
        "Model B BERTScore": scores_b[i],
        "Model A Hallucination Risk": hallucination_risk(model_a_responses[i], reference_answers[i]),
        "Model B Hallucination Risk": hallucination_risk(model_b_responses[i], reference_answers[i]),
        "Winner": winner
    })

df = pd.DataFrame(rows)

# ── Print Results ─────────────────────────────────────────────────────────────
print("===== DAY 2 EVALUATION RESULTS =====\n")
print(df.to_string(index=False))

df.to_csv("results_v2.csv", index=False)
print("\n✅ Saved to results_v2.csv")
