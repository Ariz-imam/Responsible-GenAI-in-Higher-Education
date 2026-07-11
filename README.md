# Responsible GenAI Use in Higher Education

A mixed-methods **research design** — not a technique showcase — investigating how university
students engage with generative AI (GenAI) tools, built as a portfolio piece for the TCD
studentship *"Exploring students' engagement with generative artificial intelligence tools in
higher education"* (Dr. Emma Howard, School of Computer Science & Statistics; Dr. Aibhín Bray,
School of Education).

> ⚠️ **Data status:** This repository runs on a **synthetic, clearly-labeled dataset** (n = 420)
> generated with a documented, multi-factor latent-variable model (`dataset/generate_synthetic_data.py`),
> built to design and pressure-test the full research pipeline ahead of real data collection. It
> is **not** presented as real student data anywhere in this repo. The instrument
> (`survey/questionnaire.md`) is designed to be deployed as-is for genuine data collection; every
> script downstream re-runs unmodified on real responses in place of the synthetic file.

## Research narrative

This project is organised as a research story, not a list of methods:

```
Research motivation
      ↓
Literature review (TAM, UTAUT, SRL/overreliance, AI-literacy — every construct traced to source)
      ↓
Survey design (survey/questionnaire.md)
      ↓
Construct validation & reliability (Cronbach's alpha; Responsible-AI Index, weighting justified)
      ↓
Descriptive statistics & hypothesis testing (ANOVA, t-tests, regression-based path analysis)
      ↓
Qualitative thematic analysis (NMF-assisted discovery + manual validation)
      ↓
Recommendations for higher education practice
      ↓
Exploratory supporting ML (secondary — interpretability, not predictive accuracy, is the point)
      ↓
Limitations & future work (named explicitly, not glossed over)
```

Full write-up: `report/research_report.md`.

## Repository Structure

```
Responsible-GenAI-in-Higher-Education/
├── survey/
│   └── questionnaire.md              # Instrument: demographics, 6 Likert constructs, open-ended items
├── dataset/
│   ├── generate_synthetic_data.py    # Multi-factor synthetic data generator (documented, not tuned for a good story)
│   └── survey_*.csv                  # generated / processed data
├── preprocessing/
│   └── build_features.py             # cleaning, composite construct scores, Responsible-AI Index (RAI)
├── statistics/
│   ├── run_statistics.py             # reliability, correlation, ANOVA/t-tests, regression-based path analysis
│   ├── rai_weighting_justification.py # robustness check: a priori vs equal-weight vs PCA-derived RAI
│   └── generate_report_figures.py
├── qualitative/
│   └── run_qualitative.py            # NMF topic discovery + manual-validation theming
├── ml/
│   └── run_ml.py                     # clustering (context only) + leak-free classification (exploratory, secondary)
├── explainability/
│   └── run_shap.py                   # SHAP on the classifier — interpretability, not accuracy, is the deliverable
├── dashboard/
│   └── streamlit_app.py              # interactive dashboard incl. a recommendation-logic prototype
├── report/
│   └── research_report.md            # full write-up, structured as the narrative above
└── requirements.txt
```

## Key methodological choices (and why)

- **Responsible-AI Index (RAI):** a priori, theory-informed weighting (Verification 0.30,
  Integrity 0.25, Literacy 0.20, non-Dependence 0.25), *defended* rather than assumed — a
  robustness check (`rai_weighting_justification.py`) shows 0.99+ rank agreement with equal-weight
  and PCA-derived alternatives, so the theory-driven weights aren't producing an idiosyncratic
  ranking of this sample.
- **No SEM on synthetic data, on purpose.** True latent-variable SEM would very likely show an
  artificially excellent fit here, since the data-generating process and any hypothesised
  measurement model would be circularly related. SEM is explicitly deferred to real data
  (`report/research_report.md` §10) rather than run now as a checkbox for the word "SEM" in the
  brief.
- **Classification is secondary, not the headline.** Framed throughout as answering one
  exploratory question — how much signal is in behavioural/demographic variables alone — with
  modest accuracy (0.57–0.63) reported as the expected, honest result for self-report data, and
  the SHAP feature ranking (not accuracy) as the actual output of interest.
- **No leakage:** the classifier is trained only on features independent of the label's own
  construction (hours/week, tool/task counts, resource usage, confidence, social score,
  demographics) — dependence/verification/integrity/literacy/RAI are excluded since they *are* the
  label.
- **NMF instead of Sentence-Transformers/BERTopic** for qualitative topic discovery — a stated
  practical substitution (no network access to pretrained weights), not a methodological
  preference; paired with a manual-validation pass, consistent with real thematic-analysis
  practice of not accepting algorithmic clusters uncritically.
- **Every construct traced to specific prior literature** (TAM/UTAUT, SRL/overreliance, AI
  literacy, academic integrity — see `report/research_report.md` §2), so the instrument reads as
  grounded in education research rather than invented for this project.

## Headline results (synthetic data — will be re-run on real data)

| Analysis | Result |
|---|---|
| Cronbach's alpha (3-item constructs) | 0.75–0.79 (acceptable–good) |
| RAI robustness (Spearman vs. equal/PCA weights) | 0.996 / 0.994 |
| Dependence ↔ Verification correlation | r = −0.46 |
| ANOVA: verification by discipline | F = 2.58, p = 0.037 (supported) |
| ANOVA: dependence by year of study | F = 0.53, p = 0.72 (not supported) |
| t-test: hours/week, Responsible vs High-risk | t = −4.90, p < .001 |
| Exploratory classification (Random Forest, 5-fold CV) | Acc ≈ 0.60, F1 ≈ 0.71, ROC-AUC ≈ 0.62 |
| Top SHAP feature (exploratory, secondary) | `hours_per_week` |

These numbers are intentionally modest, not inflated — the emphasis is on a coherent, honestly
reported research design, not on maximising any single metric.

## Running the Pipeline

```bash
pip install -r requirements.txt
python dataset/generate_synthetic_data.py
python preprocessing/build_features.py
python statistics/run_statistics.py
python statistics/rai_weighting_justification.py
python ml/run_ml.py
python qualitative/run_qualitative.py
python statistics/generate_report_figures.py
python explainability/run_shap.py
streamlit run dashboard/streamlit_app.py
```

## Limitations

Full discussion in `report/research_report.md` §9. Briefly: synthetic data; self-report bias;
planned convenience sampling; cross-sectional design (no causal claims); RAI weights are
theory-informed rather than empirically optimised (defended, not concealed); NMF rather than
transformer embeddings for topic discovery; regression-based path analysis rather than full SEM;
two-item subscales (Social, Literacy) show lower reliability.

## Future Work

Named explicitly in `report/research_report.md` §10: full SEM on real data; integration of
institutional module-level data; interview-based qualitative research with proper
credibility/dependability checks; design and evaluation of an AI-literacy intervention (pre/post);
extending short subscales. These are stated as a deliberately unfinished research programme, not
implied to already be complete.
