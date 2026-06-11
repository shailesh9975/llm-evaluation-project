# evaluation_engine_v3.py
# Day 3 – Weighted Scoring + Auto Report Generator

import pandas as pd
from bert_score import score as bert_score

# ── Weights (must sum to 1.0) ─────────────────────────────────────────────────
WEIGHTS = {
    "bert_score":    0.50,   # semantic accuracy — most important
    "length":        0.20,   # informativeness
    "tone":          0.20,   # clarity and professionalism
    "hallucination": 0.10,   # penalty factor
}

# ── Sample Data ───────────────────────────────────────────────────────────────
prompts = [
    "What is machine learning?",
    "Explain REST API in simple terms.",
    "What is a neural network?",
]

reference_answers = [
    "Machine learning is a subset of artificial intelligence where systems learn from data to improve performance.",
    "A REST API allows applications to communicate using HTTP methods like GET and POST over the internet.",
    "A neural network is a computational model inspired by the human brain, used to recognize patterns and make decisions.",
]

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

# ── Individual Metric Functions ───────────────────────────────────────────────

def get_bert_scores(responses, references):
    _, _, F1 = bert_score(responses, references, lang="en", verbose=False)
    return [round(f.item(), 3) for f in F1]

def length_score(response: str) -> float:
    words = len(response.split())
    if words < 10:
        return 0.2
    elif words < 20:
        return 0.6
    elif words <= 50:
        return 1.0
    else:
        return 0.8   # too long = slight penalty

def tone_score(response: str) -> float:
    """Penalise vague, casual, or low-quality language."""
    bad_phrases = ["stuff", "things", "kind of", "sort of", "etc", "and so on"]
    good_phrases = ["is a", "refers to", "means", "allows", "enables", "used to"]

    penalty = sum(0.15 for p in bad_phrases  if p in response.lower())
    bonus   = sum(0.20 for p in good_phrases if p in response.lower())

    return round(min(max(0.5 + bonus - penalty, 0.0), 1.0), 2)

def hallucination_penalty(response: str, reference: str) -> float:
    """Returns a PENALTY (subtracted from final score). Higher = worse."""
    ref_words = set(reference.lower().split())
    res_words = set(response.lower().split())
    overlap   = len(ref_words & res_words) / len(ref_words)

    if overlap >= 0.35:
        return 0.0    # low risk — no penalty
    elif overlap >= 0.15:
        return 0.1    # medium risk
    else:
        return 0.25   # high risk

# ── Weighted Final Score ──────────────────────────────────────────────────────

def final_score(bert, length, tone, hallucination_pen) -> float:
    score = (
        bert        * WEIGHTS["bert_score"] +
        length      * WEIGHTS["length"]     +
        tone        * WEIGHTS["tone"]       -
        hallucination_pen * WEIGHTS["hallucination"]
    )
    return round(max(score, 0.0), 3)

# ── Run Evaluation ────────────────────────────────────────────────────────────

print("⏳ Computing BERTScores...\n")
bert_a = get_bert_scores(model_a_responses, reference_answers)
bert_b = get_bert_scores(model_b_responses, reference_answers)

rows = []
for i, prompt in enumerate(prompts):
    la = length_score(model_a_responses[i])
    lb = length_score(model_b_responses[i])

    ta = tone_score(model_a_responses[i])
    tb = tone_score(model_b_responses[i])

    ha = hallucination_penalty(model_a_responses[i], reference_answers[i])
    hb = hallucination_penalty(model_b_responses[i], reference_answers[i])

    fa = final_score(bert_a[i], la, ta, ha)
    fb = final_score(bert_b[i], lb, tb, hb)

    winner = "Model A" if fa >= fb else "Model B"

    rows.append({
        "Prompt":              prompt,
        "A – BERTScore":       bert_a[i],
        "A – Length":          la,
        "A – Tone":            ta,
        "A – Hallucination":   ha,
        "A – Final Score":     fa,
        "B – BERTScore":       bert_b[i],
        "B – Length":          lb,
        "B – Tone":            tb,
        "B – Hallucination":   hb,
        "B – Final Score":     fb,
        "Winner":              winner,
    })

df = pd.DataFrame(rows)

# ── Print Score Table ─────────────────────────────────────────────────────────

print("===== DAY 3 WEIGHTED EVALUATION =====\n")
summary = df[["Prompt", "A – Final Score", "B – Final Score", "Winner"]]
print(summary.to_string(index=False))
df.to_csv("results_v3.csv", index=False)
print("\n✅ Full scores saved to results_v3.csv\n")

# ── Auto Report Generator ─────────────────────────────────────────────────────

def generate_report(df: pd.DataFrame) -> str:
    a_wins = (df["Winner"] == "Model A").sum()
    b_wins = (df["Winner"] == "Model B").sum()
    overall_winner = "Model A" if a_wins >= b_wins else "Model B"

    avg_a_bert = df["A – BERTScore"].mean()
    avg_b_bert = df["B – BERTScore"].mean()
    avg_a_hall = df["A – Hallucination"].mean()
    avg_b_hall = df["B – Hallucination"].mean()
    avg_a_final = df["A – Final Score"].mean()
    avg_b_final = df["B – Final Score"].mean()

    report = f"""
====================================================
         LLM EVALUATION REPORT — DAY 3
====================================================

OVERVIEW
--------
Total prompts evaluated : {len(df)}
Model A wins            : {a_wins}
Model B wins            : {b_wins}
Overall winner          : {overall_winner}

METRIC AVERAGES
---------------
                  Model A    Model B
BERTScore       :  {avg_a_bert:.3f}      {avg_b_bert:.3f}
Hallucination   :  {avg_a_hall:.3f}      {avg_b_hall:.3f}  (lower is better)
Final Score     :  {avg_a_final:.3f}      {avg_b_final:.3f}

FINDINGS
--------
- Model A achieves a higher semantic similarity to reference answers
  (BERTScore {avg_a_bert:.3f} vs {avg_b_bert:.3f}), indicating stronger accuracy.

- Model B shows higher hallucination risk (avg penalty {avg_b_hall:.3f}),
  suggesting responses drift from factual grounding more often.

- Based on weighted scoring across all metrics, {overall_winner} is
  the recommended model for production use in this evaluation set.

RECOMMENDATION
--------------
Deploy {overall_winner} for user-facing tasks.
Flag Model B responses for human review before deployment.

====================================================
"""
    return report

report_text = generate_report(df)
print(report_text)

with open("evaluation_report.txt", "w") as f:
    f.write(report_text)

print("✅ Report saved to evaluation_report.txt")
