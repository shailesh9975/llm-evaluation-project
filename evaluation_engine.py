# evaluation_engine.py
# Day 1 – LLM Response Evaluator (No API key needed)

import pandas as pd

# ── Sample Data ──────────────────────────────────────────────────────────────
prompts = [
    "What is machine learning?",
    "Explain REST API in simple terms.",
    "What is a neural network?",
]

# Simulated responses from two models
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

# ── Scoring Function ──────────────────────────────────────────────────────────
def score_response(response: str) -> dict:
    scores = {}

    # Length score (longer = more informative, up to a point)
    length = len(response.split())
    scores["length_score"] = min(length / 30, 1.0)  # max 1.0

    # Keyword quality (does it use meaningful terms?)
    quality_keywords = ["is", "means", "used", "way", "system", "subset", "modeled"]
    keyword_hits = sum(1 for w in quality_keywords if w in response.lower())
    scores["keyword_score"] = min(keyword_hits / 4, 1.0)

    # Vagueness penalty (penalize very short or vague answers)
    vague_phrases = ["stuff", "things", "kind of", "sort of"]
    penalty = sum(1 for p in vague_phrases if p in response.lower()) * 0.2
    scores["vagueness_penalty"] = round(penalty, 2)

    # Final score
    scores["final_score"] = round(
        (scores["length_score"] + scores["keyword_score"]) / 2 - scores["vagueness_penalty"],
        2
    )
    return scores

# ── Run Evaluation ────────────────────────────────────────────────────────────
rows = []
for i, prompt in enumerate(prompts):
    a = score_response(model_a_responses[i])
    b = score_response(model_b_responses[i])
    winner = "Model A" if a["final_score"] >= b["final_score"] else "Model B"
    rows.append({
        "Prompt": prompt,
        "Model A Response": model_a_responses[i],
        "Model B Response": model_b_responses[i],
        "Model A Score": a["final_score"],
        "Model B Score": b["final_score"],
        "Winner": winner
    })

# ── Output ────────────────────────────────────────────────────────────────────
df = pd.DataFrame(rows)
print("\n===== LLM EVALUATION RESULTS =====\n")
print(df[["Prompt", "Model A Score", "Model B Score", "Winner"]].to_string(index=False))

df.to_csv("results.csv", index=False)
print("\n✅ Full results saved to results.csv")
