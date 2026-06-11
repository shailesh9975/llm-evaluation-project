# streamlit_app.py
# Day 4 – LLM Evaluation Dashboard

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from difflib import SequenceMatcher

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LLM Evaluation Dashboard",
    page_icon="🧠",
    layout="wide"
)

# ── Weights ───────────────────────────────────────────────────────────────────
WEIGHTS = {
    "bert_score":    0.50,
    "length":        0.20,
    "tone":          0.20,
    "hallucination": 0.10,
}

# ── Metric Functions (same as Day 3) ─────────────────────────────────────────

def get_bert_scores(responses, references):
    scores = []

    for response, reference in zip(responses, references):
        similarity = SequenceMatcher(
            None,
            response.lower(),
            reference.lower()
        ).ratio()

        scores.append(round(similarity, 3))

    return scores
def length_score(response):
    words = len(response.split())
    if words < 10:   return 0.2
    elif words < 20: return 0.6
    elif words <= 50: return 1.0
    else:            return 0.8

def tone_score(response):
    bad   = ["stuff", "things", "kind of", "sort of", "etc", "and so on"]
    good  = ["is a", "refers to", "means", "allows", "enables", "used to"]
    penalty = sum(0.15 for p in bad  if p in response.lower())
    bonus   = sum(0.20 for p in good if p in response.lower())
    return round(min(max(0.5 + bonus - penalty, 0.0), 1.0), 2)

def hallucination_penalty(response, reference):
    ref_words = set(reference.lower().split())
    res_words = set(response.lower().split())
    overlap   = len(ref_words & res_words) / len(ref_words)
    if overlap >= 0.35:  return 0.0
    elif overlap >= 0.15: return 0.1
    else:                return 0.25

def final_score(bert, length, tone, hall_pen):
    s = (bert   * WEIGHTS["bert_score"] +
         length * WEIGHTS["length"]     +
         tone   * WEIGHTS["tone"]       -
         hall_pen * WEIGHTS["hallucination"])
    return round(max(s, 0.0), 3)

def risk_label(penalty):
    if penalty == 0.0:   return "🟢 Low"
    elif penalty == 0.1: return "🟡 Medium"
    else:                return "🔴 High"

# ── UI ────────────────────────────────────────────────────────────────────────

st.title("🧠 LLM Evaluation Dashboard")
st.caption("Compare two model responses across accuracy, tone, and hallucination risk")

st.divider()

# ── Input Section ─────────────────────────────────────────────────────────────
st.subheader("📝 Enter Evaluation Data")

num_prompts = st.slider("Number of prompts to evaluate", 1, 5, 3)

prompts, references, responses_a, responses_b = [], [], [], []

for i in range(num_prompts):
    st.markdown(f"**Prompt {i+1}**")
    col1, col2 = st.columns(2)
    with col1:
        p = st.text_input(f"Prompt {i+1}", key=f"p{i}",
                          placeholder="e.g. What is machine learning?")
        r = st.text_area(f"Reference Answer {i+1}", key=f"r{i}", height=80,
                         placeholder="Ideal / ground truth answer")
    with col2:
        a = st.text_area(f"Model A Response {i+1}", key=f"a{i}", height=80,
                         placeholder="Model A's response")
        b = st.text_area(f"Model B Response {i+1}", key=f"b{i}", height=80,
                         placeholder="Model B's response")

    prompts.append(p)
    references.append(r)
    responses_a.append(a)
    responses_b.append(b)

    st.divider()

# ── Run Evaluation ────────────────────────────────────────────────────────────
if st.button("🚀 Run Evaluation", type="primary"):

    # Validate inputs
    if any(x.strip() == "" for x in prompts + references + responses_a + responses_b):
        st.error("Please fill in all fields before running the evaluation.")
        st.stop()

    with st.spinner("Computing BERTScores..."):
        bert_a = get_bert_scores(responses_a, references)
        bert_b = get_bert_scores(responses_b, references)

    rows = []
    for i in range(num_prompts):
        la, lb = length_score(responses_a[i]), length_score(responses_b[i])
        ta, tb = tone_score(responses_a[i]),   tone_score(responses_b[i])
        ha, hb = hallucination_penalty(responses_a[i], references[i]), \
                 hallucination_penalty(responses_b[i], references[i])
        fa, fb = final_score(bert_a[i], la, ta, ha), \
                 final_score(bert_b[i], lb, tb, hb)
        winner = "Model A" if fa >= fb else "Model B"

        rows.append({
            "Prompt":           prompts[i],
            "A – BERTScore":    bert_a[i],
            "A – Tone":         ta,
            "A – Hallucination":risk_label(ha),
            "A – Final Score":  fa,
            "B – BERTScore":    bert_b[i],
            "B – Tone":         tb,
            "B – Hallucination":risk_label(hb),
            "B – Final Score":  fb,
            "Winner":           winner,
        })

    df = pd.DataFrame(rows)

    # ── Results Table ─────────────────────────────────────────────────────────
    st.subheader("📊 Evaluation Results")
    st.dataframe(df, use_container_width=True)

    # ── Bar Chart ─────────────────────────────────────────────────────────────
    st.subheader("📈 Final Score Comparison")
    fig = go.Figure(data=[
        go.Bar(name="Model A", x=df["Prompt"], y=df["A – Final Score"],
               marker_color="#4C9BE8"),
        go.Bar(name="Model B", x=df["Prompt"], y=df["B – Final Score"],
               marker_color="#E8834C"),
    ])
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Final Score", range=[0, 1]),
        xaxis=dict(title="Prompt"),
        legend=dict(orientation="h", y=1.1),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Winner Banner ─────────────────────────────────────────────────────────
    a_wins = (df["Winner"] == "Model A").sum()
    b_wins = (df["Winner"] == "Model B").sum()
    overall = "Model A 🏆" if a_wins >= b_wins else "Model B 🏆"

    st.subheader("🏆 Overall Winner")
    col1, col2, col3 = st.columns(3)
    col1.metric("Model A Wins", a_wins)
    col2.metric("Model B Wins", b_wins)
    col3.metric("Overall Winner", overall)

    # ── Download Button ───────────────────────────────────────────────────────
    st.subheader("⬇️ Download Results")
    csv = df.to_csv(index=False)
    st.download_button(
        label="Download CSV",
        data=csv,
        file_name="evaluation_results.csv",
        mime="text/csv"
    )
