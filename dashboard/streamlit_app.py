"""
streamlit_app.py
Interactive dashboard for the Responsible GenAI in Higher Education project.

Run locally with:
    streamlit run dashboard/streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import json
from pathlib import Path
import plotly.express as px
import joblib

ROOT = Path(__file__).parent.parent

st.set_page_config(page_title="Responsible GenAI in Higher Education", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "dataset" / "survey_with_topics.csv")
    stats = json.load(open(ROOT / "statistics" / "statistics_results.json"))
    ml = json.load(open(ROOT / "ml" / "ml_results.json"))
    qual = json.load(open(ROOT / "qualitative" / "qualitative_results.json"))
    shap_res = json.load(open(ROOT / "explainability" / "shap_results.json"))
    return df, stats, ml, qual, shap_res

df, stats, ml, qual, shap_res = load_data()

st.title("📊 Responsible GenAI Use in Higher Education")
st.caption(
    "Mixed-methods dashboard | **Synthetic demonstration dataset** (n={}) — "
    "built to validate the analysis pipeline ahead of real data collection.".format(len(df))
)
st.warning(
    "⚠️ This dashboard currently displays **synthetic data** generated to demonstrate "
    "the full analysis pipeline. Real survey responses will replace this dataset once "
    "collected.", icon="⚠️"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Statistics", "ML: Clustering & Classification", "Qualitative Themes", "Recommendations"]
)

# ------------------------------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Respondents", len(df))
    c2.metric("Avg. hours/week on GenAI", round(df.hours_per_week.mean(), 1))
    c3.metric("Avg. Responsible AI Index", round(df.responsible_ai_index.mean(), 1))
    c4.metric("% Classified Responsible", f"{(df.responsible_use_label=='Responsible').mean()*100:.0f}%")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x="discipline", color="responsible_use_label", barmode="group",
                            title="Responsible-Use Label by Discipline")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = px.box(df, x="year_of_study", y="responsible_ai_index",
                       title="Responsible AI Index by Year of Study")
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.histogram(df, x="responsible_ai_index", nbins=30,
                         title="Distribution of Responsible AI Index (0-100)")
    st.plotly_chart(fig3, use_container_width=True)

# ------------------------------------------------------------------
with tab2:
    st.subheader("Reliability (Cronbach's Alpha)")
    alpha_df = pd.DataFrame(stats["cronbach_alpha"]).T
    st.dataframe(alpha_df)

    st.subheader("Correlation Highlights")
    st.json(stats["correlation_highlights"])

    st.subheader("Hypothesis Tests")
    st.write("**ANOVA — Dependence by Year of Study**", stats["anova_dependence_by_year"])
    st.write("**ANOVA — Verification by Discipline**", stats["anova_verification_by_discipline"])
    st.write("**t-test — Hours/week: Responsible vs High-risk**", stats["ttest_hours_by_riskgroup"])

    st.subheader("Sequential Path Analysis (Regression-Based)")
    for name, path in stats["path_analysis_results"].items():
        st.write(f"**{name}**  (R² = {path['r_squared']})")
        st.json(path["coefficients"])

# ------------------------------------------------------------------
with tab3:
    st.subheader("Clustering — Usage Behaviour Profiles")
    st.write(f"Chosen k = {ml['clustering']['chosen_k']} (silhouette = {ml['clustering']['chosen_silhouette']})")
    fig4 = px.scatter(df, x="pca1", y="pca2", color=df["usage_cluster"].astype(str),
                       title="PCA Projection of Usage Clusters", hover_data=["discipline", "year_of_study"])
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Classification — Responsible vs High-risk")
    cls_df = pd.DataFrame(ml["classification"]).T[["test_accuracy", "precision", "recall", "f1",
                                                     "roc_auc", "cv_5fold_accuracy_mean"]]
    st.dataframe(cls_df)
    st.caption(ml["classification_feature_note"])

    st.subheader("SHAP Feature Importance")
    st.image(str(ROOT / "figures" / "shap_top_features.png"))
    st.json(shap_res["top_10_features"])

# ------------------------------------------------------------------
with tab4:
    st.subheader("Topic Discovery — Benefits (D1)")
    for t in qual["benefits_topics"]["topics"]:
        st.write(f"**Topic {t['topic_id']}:** " + ", ".join(t["top_terms"]))
    st.bar_chart(pd.Series(qual["benefits_topics"]["topic_prevalence"]))

    st.subheader("Topic Discovery — Concerns (D2)")
    for t in qual["concerns_topics"]["topics"]:
        st.write(f"**Topic {t['topic_id']}:** " + ", ".join(t["top_terms"]))
    st.bar_chart(pd.Series(qual["concerns_topics"]["topic_prevalence"]))

    st.subheader("Manual Theme Coding (face-validity check)")
    st.bar_chart(pd.Series(qual["manual_theme_distribution_D1"]))

# ------------------------------------------------------------------
with tab5:
    st.subheader("Responsible AI Recommendations Engine")
    st.caption(
        "Enter (or select a synthetic respondent's) construct scores to generate "
        "individualized, rule-based guidance — translating analytics into actionable "
        "guidance, as called for in the source PhD brief."
    )

    def generate_recommendations(dependence, verification, literacy, integrity):
        recs = []
        if dependence >= 3.5 and verification < 3.0:
            recs.append("Use GenAI tools for **explanation and feedback**, not direct answers — "
                        "try asking it to critique your own attempt rather than solve the problem first.")
        if verification < 3.0:
            recs.append("Build a **verification habit**: cross-check AI outputs against a textbook, "
                        "lecture notes, or a peer before submitting work.")
        if literacy < 3.0:
            recs.append("Attend (or request) an **AI-literacy workshop** covering GenAI's known "
                        "failure modes — hallucination, outdated information, and confident-but-wrong answers.")
        if integrity < 3.0:
            recs.append("Clarify your module's **GenAI disclosure policy** with your instructor — "
                        "uncertainty about what's permitted is itself a risk factor.")
        if dependence >= 3.5 and literacy >= 3.5:
            recs.append("Your literacy is strong relative to your dependence — consider **structured "
                        "self-limits** (e.g., attempt problems for 15 minutes before consulting AI) "
                        "rather than literacy training.")
        if not recs:
            recs.append("Current profile shows a healthy balance of verification, literacy, and "
                        "independent effort — no specific intervention indicated.")
        return recs

    colA, colB = st.columns([1, 2])
    with colA:
        st.markdown("**Select a respondent from the dataset**")
        rid = st.selectbox("Response ID", df["response_id"].tolist())
        row = df[df.response_id == rid].iloc[0]
        st.metric("Dependence", round(row.dependence_score, 2))
        st.metric("Verification", round(row.verification_score, 2))
        st.metric("Literacy", round(row.literacy_score, 2))
        st.metric("Integrity", round(row.integrity_score, 2))
        st.metric("Responsible AI Index", round(row.responsible_ai_index, 1))

    with colB:
        st.markdown("**Generated recommendations**")
        for r in generate_recommendations(row.dependence_score, row.verification_score,
                                           row.literacy_score, row.integrity_score):
            st.markdown(f"- {r}")

    st.divider()
    st.subheader("Evidence-Based Recommendations (draft, pending real data)")
    st.markdown("""
    Based on the (synthetic) pipeline output, the kind of recommendations this
    methodology would surface once run on real data include:

    1. **Target intervention by usage intensity, not usage per se.** Hours/week
       was the strongest behavioural predictor of the Responsible/High-risk
       split — suggesting AI-literacy interventions should be triggered by
       usage-intensity thresholds rather than blanket policies.
    2. **Literacy → Verification is a stronger lever than restriction.**
       The Sequential Path Analysis shows literacy positively predicts verification
       behaviour, while dependence negatively predicts it — supporting
       instruction-based interventions over access restriction.
    3. **Discipline-specific guidance.** Verification behaviour differs
       significantly by discipline — a single institution-wide policy may be
       less effective than discipline-tailored guidance.
    4. **Address the disclosure gap.** Open-ended responses show concern
       about *unclear policy*, not just personal overuse — suggesting
       institutional clarity is itself an intervention lever.
    """)
    st.info("These will be re-validated once real survey data replaces the synthetic set.")
