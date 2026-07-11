# Responsible GenAI Use in Higher Education

This project explores how university students use Generative AI (GenAI) tools such as ChatGPT
for learning.

The aim of this project is not to build another AI application. It demonstrates how a
mixed-methods research study can be designed, analysed, and reported to investigate students'
use of GenAI in higher education — and, throughout, *why* each methodological choice was made,
not just what was done.

> **Central research question:**
> How do university students use Generative AI, and what factors are associated with responsible
> AI use?

---

## About the Dataset

This repository uses a **synthetic dataset** of **420 simulated student responses**, generated
from a documented, multi-factor latent-variable model (`dataset/generate_synthetic_data.py`) —
not random noise, and not tuned to produce a flattering story. It is clearly labelled as
synthetic throughout the project and exists only to design and pressure-test the complete
research workflow before real data collection.

The survey questionnaire (`survey/questionnaire.md`) is ready to be deployed as-is for real data
collection. Once real responses replace the synthetic file, every script downstream re-runs
unmodified.

---

## Research Workflow

The project follows the same sequence a real educational research study would use — every stage
answers the same research question above, rather than existing to showcase a technique:

```
Research Motivation
        ↓
Literature Review
        ↓
Survey Design
        ↓
Data Preparation & Construct Validation (Responsible-AI Index, justified — see below)
        ↓
Reliability Analysis
        ↓
Statistical Analysis (correlation, ANOVA, t-tests, regression-based path analysis)
        ↓
Qualitative Analysis
        ↓
Recommendations
        ↓
Exploratory Machine Learning (secondary — interpretability over accuracy)
        ↓
Limitations and Future Work
```

Full write-up: `report/research_report.md`.

---

## Repository Structure

```
Responsible-GenAI-in-Higher-Education/
├── survey/
│   └── questionnaire.md              # Instrument: demographics, 6 Likert constructs, open-ended items
├── dataset/
│   ├── generate_synthetic_data.py    # Multi-factor synthetic data generator (documented)
│   └── *.csv                         # generated / processed data
├── preprocessing/
│   └── build_features.py             # cleaning, composite construct scores, Responsible-AI Index
├── statistics/
│   ├── run_statistics.py             # reliability, correlation, ANOVA/t-tests, path analysis
│   ├── rai_weighting_justification.py # RAI weighting robustness check
│   └── generate_report_figures.py    # figures/ output
├── qualitative/
│   └── run_qualitative.py            # topic modelling + manual review
├── ml/
│   └── run_ml.py                     # clustering + leak-free classification (exploratory)
├── explainability/
│   └── run_shap.py                   # SHAP — interpretation over accuracy
├── dashboard/
│   └── streamlit_app.py              # interactive dashboard + recommendation-logic prototype
├── figures/                          # all generated plots (PNG)
├── report/
│   └── research_report.md            # full write-up, structured as the workflow above
├── README.md
└── requirements.txt
```

---

## Project Components

### Survey
A questionnaire measuring AI usage, responsible AI behaviour, learning impact, AI literacy,
academic integrity, and student perceptions of GenAI — plus open-ended questions feeding the
qualitative analysis. Every construct is traced to a specific strand of prior literature (TAM,
UTAUT, self-regulated-learning/overreliance research, AI-literacy frameworks — see
`report/research_report.md` §2), so the instrument reads as grounded in education research
rather than invented for this project.

### Statistical Analysis
Reliability analysis (Cronbach's alpha), correlation analysis, ANOVA, independent t-tests, and a
regression-based path analysis examining relationships between AI usage, responsible AI
behaviour, and learning outcomes.

### Responsible AI Index (RAI) — and why it's defensible
The RAI summarises responsible AI behaviour by combining four dimensions: Verification, Academic
Integrity, AI Literacy, and low Dependence on AI. The weights (Verification 0.30, Integrity 0.25,
Literacy 0.20, non-Dependence 0.25) are **theory-informed, chosen a priori** — not fitted to this
sample — because an empirically optimised weighting would describe this particular dataset's
covariance structure rather than encode a portable definition of "responsible use."

To check that choice isn't doing idiosyncratic work, it was compared against two purely
data-driven alternatives (`rai_weighting_justification.py`): an equal-weight composite, and a
PCA-derived score. Rank agreement (Spearman) was **0.996** against equal weights and **0.994**
against PCA weights — the rankings stay almost identical across methods, so the conclusions don't
depend on which weighting scheme is used.

### Qualitative Analysis
Open-ended responses are analysed in two stages: computational topic discovery (TF-IDF + NMF),
followed by manual review. NMF was used instead of Sentence-Transformers/BERTopic because the
development environment has no network access to download pretrained transformer weights — a
practical constraint, not a methodological preference — and the manual-validation pass exists
precisely because algorithmic topic clusters are candidates to be checked, not conclusions to be
trusted outright. The goal is identifying genuine themes in how students describe GenAI's
benefits, concerns, and boundaries, not just surfacing keywords.

### Exploratory Machine Learning
Included as a supporting analysis, not the project's main contribution: can responsible AI use be
predicted from behavioural and demographic information alone? To avoid data leakage, every
variable used to build the RAI (verification, integrity, literacy, dependence scores) is excluded
from the classifier's features — only independent behavioural/demographic variables are used.
Model interpretation via SHAP is emphasised over predictive accuracy, since a very high accuracy
here would suggest leakage rather than genuine signal.

---

## Results

Based on the synthetic dataset, included only to demonstrate the pipeline:

| Analysis | Result |
|---|---|
| Cronbach's alpha | 0.75–0.79 |
| RAI weighting robustness (Spearman vs. equal / PCA weights) | 0.996 / 0.994 |
| Dependence vs Verification correlation | r = −0.46 |
| Verification by discipline (ANOVA) | F = 2.58, p = 0.037 |
| Dependence by year of study (ANOVA) | Not significant (F = 0.53, p = 0.72) |
| Responsible vs High-risk users (t-test) | t = −4.90, p < 0.001 |
| Random Forest accuracy | 57% |
| Logistic Regression accuracy | 61% |
| Best F1-score | 0.71 |
| Best ROC-AUC | 0.68 |
| Most important predictor (SHAP) | Hours of GenAI use per week |

The machine learning results are intentionally modest. Educational behaviour is influenced by
many personal and contextual factors, so high predictive accuracy would be unrealistic — and
would itself be a red flag for leakage on self-report survey data. The emphasis throughout is
understanding student behaviour, not maximising a classifier's accuracy.

---

## Running the Project

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the pipeline **in this order** — several scripts read files created by earlier ones, so this
sequence matters (`run_qualitative.py` needs `run_ml.py`'s cluster output, and
`generate_report_figures.py` needs `run_qualitative.py`'s topic output):

```bash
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

---

## Limitations

This project is a research prototype. Key limitations:

- The dataset is synthetic rather than collected from real students.
- The planned study relies on self-reported survey responses.
- The proposed sampling strategy is convenience sampling, not random sampling.
- The study is cross-sectional, so causal conclusions cannot be drawn.
- The Responsible AI Index is theory-driven rather than empirically optimised — a deliberate
  choice, defended by the weighting robustness check above rather than left unjustified.
- Topic modelling uses NMF instead of transformer embeddings, since the development environment
  has no network access to pretrained model weights.
- The path analysis is regression-based, not full latent-variable SEM — deliberately: fitting
  true SEM to this synthetic dataset would very likely show an artificially excellent fit, since
  the data-generating process and any hypothesised measurement model would be circularly related.
  A genuine SEM test needs real response variance the synthetic generator can't honestly provide,
  so it's deferred to real data (see Future Work) rather than run now as a checkbox.
- The two-item Likert subscales (Social, Literacy) show lower reliability than the three-item
  ones — a concrete target for instrument revision.

Full discussion in `report/research_report.md` §9.

---

## Future Work

- Collect real student responses via the instrument in `survey/questionnaire.md`.
- Fit full Structural Equation Modelling (SEM) on real data.
- Integrate institutional module-level information (assessment type, module GenAI policy, actual
  grades).
- Conduct interview-based qualitative research, with multiple coders and proper
  credibility/dependability checks.
- Design and evaluate an AI-literacy intervention using a pre/post design, building on the
  recommendation logic prototyped in `dashboard/streamlit_app.py`.
- Expand the Social and Literacy subscales beyond two items.

These are stated as a deliberately unfinished research programme, not implied to already be
complete.

---

## Full Report

The complete research report — methodology, results, discussion, and references — is in:

```
report/research_report.md
```
