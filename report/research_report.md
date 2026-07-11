# Understanding Student Engagement with Generative AI in Higher Education: A Mixed-Methods Study

**Status note:** This report is written from a **synthetic dataset** (n = 420), generated with a
documented latent-variable model, to design and pressure-test the full research pipeline —
instrument, reliability testing, hypothesis testing, thematic analysis, and exploratory
supporting ML — ahead of real data collection. All figures below are real outputs of real code
run on that synthetic data; none are invented. They describe simulated respondents, not actual
students, and are written to be re-run unmodified once `dataset/survey_responses_synthetic.csv`
is replaced by genuine responses collected via the instrument in `survey/questionnaire.md`.

---

## Abstract

Generative AI (GenAI) tools such as ChatGPT are now a routine part of university students'
academic lives, yet how students actually engage with them — and with what consequences for
confidence, dependence, critical verification, and academic integrity — remains poorly
understood. This study proposes a mixed-methods design combining a theory-grounded Likert
instrument (drawing on the Technology Acceptance Model and self-regulated-learning literature), a
composite Responsible-AI Index (RAI), reliability and hypothesis testing, thematic analysis of
open-ended responses, and — as a secondary, exploratory analysis rather than the study's
centrepiece — behavioural prediction of responsible vs. high-risk use. Piloted on a synthetic
dataset (n = 420) built from a documented, multi-factor latent structure, the design recovers
theoretically expected relationships (e.g., dependence negatively associated with verification,
r = −0.46) and produces defensible, modest-effect-size results consistent with what self-report
educational survey data typically yields. The primary contribution is the research design itself
— a validated instrument, an academically justified index, and an integrated
quantitative–qualitative analysis plan — ready for deployment with real students.

## 1. Research Motivation

Universities are grappling with how to integrate GenAI tools responsibly into student learning.
Public and institutional discourse tends to polarise between unconditional adoption and blanket
restriction, and neither position is well supported by systematic evidence of how students
actually use these tools day to day. This project was motivated by direct classroom observation,
during a prior role as Assistant Professor, of increasing and highly variable student reliance on
GenAI tools for coursework — some students using them as a scaffold for understanding, others
substituting them for engagement with the material entirely. That variability, and the absence of
a shared evidence base for responding to it, is the study's starting point.

The central research questions are:

1. How do students engage with GenAI tools — how often, for what purposes, and with what
   self-reported confidence, dependence, and verification behaviour?
2. Do these constructs relate to one another in the directions the literature would predict (e.g.,
   dependence undermining verification; literacy buffering that effect)?
3. What do students themselves say are the benefits, concerns, and boundaries of their own use,
   and how do these qualitative accounts relate to their quantitative profile?
4. *(Secondary, exploratory)* To what extent can responsible vs. high-risk use be predicted from
   behavioural and demographic variables alone, and which variables matter most?

## 2. Literature Review

**Technology acceptance.** The Technology Acceptance Model (TAM; Davis, 1989) and its extension,
the Unified Theory of Acceptance and Use of Technology (UTAUT; Venkatesh, Morris, Davis, & Davis,
2003), remain the dominant lenses for studying GenAI adoption in education, typically via
perceived usefulness and ease of use. Recent work extends both frameworks specifically to
ChatGPT: a TAM-based validation study of ChatGPT usefulness among university stakeholders
(Ravšelj et al., 2024); an extension incorporating subjective norms, ethics, and trust into TAM
for student AI-tool adoption (ScienceDirect, 2025); and an integrated TAM–TPB–SDT framework with
SEM validation for GenAI adoption in higher education (ScienceDirect, 2026). A 2026 meta-analysis
(Xue, Mahat, & Ghazali) interrogates whether TAM's constructs still hold under GenAI's adaptive,
autonomous characteristics, versus earlier, simpler educational technologies — directly motivating
this study's **Confidence** and **Dependence** constructs, which extend beyond simple
usefulness/ease-of-use to capture GenAI-specific reliance patterns.

**Self-regulated learning (SRL) and overreliance.** Closer to this study's core concern, a 2026
mixed-methods study (ScienceDirect) explicitly examines "self-regulation and overreliance on
artificial intelligence" as a paradox in higher education, reporting overreliance prevalence
estimates of 16–25% across recent studies and cautioning that frequency of use alone does not
establish reduced learning or self-regulation. This directly motivates the design choice **not**
to rely on usage frequency alone, but to measure Dependence and Verification as separate
constructs. A related study (PMC, 2025) models AI literacy and SRL as joint predictors of writing
performance and well-being via SEM, finding SRL the stronger predictor — motivating this study's
**Literacy** construct as distinct from Verification/Dependence rather than collapsed into one
undifferentiated "AI attitude" scale. A self-determination-theory-grounded study of 1,056 students
(PMC, 2025) further links psychological need satisfaction to AI literacy via SRL strategies,
informing the **Social/belonging** construct.

**AI literacy frameworks.** Beyond technical fluency, recent work (arXiv, 2026) argues for
"relational AI literacy" — competence in managing the epistemic and social dynamics of iterative
AI use — developed through naturalistic interaction rather than formal instruction alone. This
motivates treating AI literacy as a construct that may not be fully captured by a short Likert
scale (Section 6, Limitations), and motivates asking directly, in the open-ended items, how
students describe their own boundaries around AI use rather than inferring literacy solely from
closed items.

**Academic integrity and disclosure.** Several of the above studies note that unclear
institutional policy — not just individual overuse — is itself a risk factor, motivating this
study's **Integrity** construct (module policy awareness, disclosure comfort), and echoed in the
qualitative findings (Section 5) where "unclear policy" recurs as a concern independent of
personal dependence.

**Positioning of this work.** Unlike most cited studies, which fit full latent-variable SEM to
establish theoretical model fit on real data, this study prioritises a lightweight, fully
reproducible pipeline (reliability analysis, correlation, hypothesis testing, a regression-based
path model, and qualitative theming) intended as a research-design prototype ahead of a funded
PhD's proper SEM-based analysis — deliberately not a substitute for one. This scoping decision is
discussed further in Section 7.

*(Full bibliographic details below; some venue/year metadata retrieved via web search on
2026-07-10/11 and flagged for full-text verification before inclusion in any final submission.)*

- Davis, F. D. (1989). Perceived usefulness, perceived ease of use, and user acceptance of
  information technology. *MIS Quarterly*, 13(3), 319–340.
- Venkatesh, V., Morris, M. G., Davis, G. B., & Davis, F. D. (2003). User acceptance of
  information technology: Toward a unified view. *MIS Quarterly*, 27(3), 425–478.
- Ravšelj et al. (2024). A Technology Acceptance Model-based study of ChatGPT in higher
  education. *(EJ1470355, ERIC)*.
- Extending the technology acceptance model: subjective norms, ethics, and trust in AI tool
  adoption among students. *ScienceDirect* (2025).
- Modeling generative AI adoption in higher education: An integrated TAM–TPB–SDT framework with
  SEM validation. *ScienceDirect* (2026).
- Xue, L., Mahat, J., & Ghazali, N. (2026). Technology Acceptance Model in Artificial
  Intelligence in Education: A Meta-Analysis. *SAGE Open*.
- Self-regulation and overreliance on artificial intelligence: Unpacking a paradox through a
  mixed-methods study in higher education. *ScienceDirect* (2026).
- Exploring how AI literacy and self-regulated learning relate to student writing performance
  and well-being in generative AI-supported higher education. *PMC* (2025).
- Artificial Intelligence in Higher Education: The impact of need satisfaction on AI literacy
  mediated by self-regulated learning strategies. *PMC* (2025).
- Learning to live with AI: How students develop AI literacy through naturalistic ChatGPT
  interaction. *arXiv:2601.20749* (2026).

## 3. Survey Design

A 5-section questionnaire (`survey/questionnaire.md`) covering demographics, GenAI usage
behaviour, 16 five-point Likert items across six constructs (Confidence, Dependence,
Verification, Integrity, Social, Literacy — each grounded in a specific literature strand above),
four open-ended prompts (benefits, concerns, an avoidance example, and suggestions), and
module/resource-usage context — directly matching the data sources named in the studentship
brief (surveys, usage, module information; interviews are discussed as future work in Section 7).

## 4. Construct Validation and the Responsible-AI Index

### 4.1 Reliability
Cronbach's alpha was computed per construct (`statistics/run_statistics.py`):

| Construct | Items | α | 95% CI |
|---|---|---|---|
| Confidence | 3 | 0.748 | [0.703, 0.787] |
| Dependence | 3 | 0.760 | [0.718, 0.798] |
| Verification | 3 | 0.789 | [0.752, 0.822] |
| Integrity | 3 | 0.777 | [0.737, 0.812] |
| Social | 2 | 0.628 | [0.549, 0.693] |
| Literacy | 2 | 0.658 | [0.586, 0.718] |

Three-item constructs reach acceptable-to-good reliability (α ≈ 0.75–0.79). The two 2-item scales
are lower, consistent with the known downward bias of alpha for short scales, and are the concrete,
named target for instrument revision (extend to 3–4 items) before live deployment.

### 4.2 The Responsible-AI Index (RAI) and its justification
The RAI is a 0–100 composite, defined **a priori**:

```
RAI = 0.30·Verification + 0.25·Integrity + 0.20·Literacy + 0.25·(100 − Dependence)
```

This is a **theory-informed composite, not a statistically optimised score**. The weights reflect
the relative emphasis the reviewed literature places on verification behaviour and integrity
awareness as the most direct behavioural markers of responsible use, with literacy and
non-dependence weighted somewhat lower as more diffuse, longer-horizon factors. An empirically
optimised weighting (e.g., fit to maximise this sample's variance or predict an outcome) would
describe this particular synthetic sample's covariance structure rather than encode a portable,
theory-driven definition of "responsible use" — the wrong target for an index meant to travel
across cohorts and, eventually, real data.

To check that this a priori choice is not doing idiosyncratic work, two purely data-driven
alternatives were computed as a **robustness check, not a replacement**
(`statistics/rai_weighting_justification.py`): an equal-weight composite, and a
PCA-derived single-component score. Rank agreement (Spearman) with the a priori RAI was **0.996**
(equal weights) and **0.994** (PCA weights); the first principal component explained 50.2% of
variance across the four facets, with loadings reasonably balanced (0.39–0.57) rather than
dominated by any single facet. This indicates the theory-informed weighting is not producing an
eccentric ranking relative to the data's own structure — a reasonable defence for keeping the
a priori formula, while still reporting the alternative-weighting check transparently rather than
asserting the choice needed no justification at all.

## 5. Descriptive Statistics and Hypothesis Testing

Three pre-specified hypotheses were tested:

- **H1 (dependence varies by year of study):** not supported. ANOVA F = 0.528, p = 0.715.
- **H2 (verification varies by discipline):** supported. ANOVA F = 2.582, p = 0.037 — plausible,
  given disciplinary variation in what "verification" looks like in practice (e.g., testable code
  output vs. essay argumentation).
- **H3 (Responsible vs. High-risk groups differ in usage intensity):** strongly supported.
  Independent-samples t-test, t = −4.90, p < .001 (High-risk M = 7.38 hrs/week vs. Responsible M =
  5.76 hrs/week).

Correlational structure matches theoretical expectation: dependence–verification r = −0.46;
literacy–verification r = 0.48; verification–RAI r = 0.81 — the last of these by partial
construction (verification is a direct RAI component) but still informative in showing
verification, specifically, tracks the composite index more closely than the other components.

A regression-based path analysis (`statistics/run_statistics.py`) approximated the hypothesised
chain usage → dependence → verification → confidence via sequential OLS regressions. This is
explicitly **not** labelled SEM — it has no latent measurement model and no simultaneous
parameter estimation — and is reported as what it is: a directional hypothesis-checking tool, not
a substitute for the full SEM a real dataset would warrant (Section 7).

- Hours → Dependence: β = 0.083 (p < .001), R² = 0.114
- Dependence, Literacy → Verification: β(dependence) = −0.373, β(literacy) = 0.376 (both p <
  .001), R² = 0.340
- Verification, Dependence → Confidence: β(verification) = 0.184, β(dependence) = 0.216 (both p <
  .01), R² = 0.044 — a low R² that is itself informative, suggesting confidence depends on factors
  beyond usage-behaviour constructs alone (e.g., prior academic self-efficacy — not currently
  captured, and a concrete gap for the live instrument to address).

An external-validation check regressed RAI's own components against an *independent* behaviour
(resource usage — library/office-hours/study-group frequency per week) and found no significant
relationship (R² = 0.004, all p > .38). This null result is reported rather than omitted: it
suggests the RAI is not simply proxying for general studiousness, at least in this synthetic
simulation.

## 6. Qualitative Thematic Analysis

### 6.1 Method
Open-ended responses (benefits, concerns, an avoidance example, suggestions) were analysed in two
complementary stages, following an approach consistent with reflexive thematic analysis practice
(Braun & Clarke, 2006) adapted for a mixed-methods pipeline:

1. **Computational theme discovery.** Responses were vectorised with TF-IDF and decomposed into
   candidate topics via Non-negative Matrix Factorisation (NMF), four topics per open-text field.
   This is a **practical substitution, not a methodological preference**: the development
   environment has no network access to download pretrained transformer weights, so Sentence-BERT
   embeddings + BERTopic — the intended production approach for richer semantic clustering on real
   transcripts — could not be run here. NMF over TF-IDF is a legitimate, if less semantically rich,
   alternative for surfacing candidate themes from term co-occurrence, and this substitution is
   stated explicitly rather than presented as a considered preference.
2. **Manual validation.** Computational topics are candidates, not conclusions — the standard
   caution in thematic analysis is that algorithmic clustering proposes groupings by lexical
   co-occurrence, which can both split a single real theme across topics and merge distinct ones
   that happen to share vocabulary. An independent manual coding pass, reading a sample of
   responses per field and assigning theme labels by hand, was run as a face-validity check
   against the NMF topics rather than accepting them uncritically.

### 6.2 Trustworthiness
On synthetic data, formal credibility/dependability/confirmability checks (Lincoln & Guba, 1985)
are of limited value — the "themes" are partly artefacts of the template-based text generator, not
genuine participant meaning-making, and this is stated as a hard limit on what this stage can
demonstrate (Section 7). What the synthetic pass *does* establish is a working, two-stage
methodology — computational discovery, then manual validation and cross-checking against the
quantitative profile — that is ready to be applied with the epistemic seriousness real interview
or open-response data requires: multiple coders for inter-rater reliability, an audit trail of
coding decisions, and negative-case checking (actively looking for responses that complicate the
emerging theme, not just confirm it).

### 6.3 Findings
Manual coding of the "benefits" field (n = 420) found: Time-saving/efficiency (n=158),
Confidence/tutoring (n=100), Writing support (n=73), Conceptual understanding (n=47), Other
(n=42). Cross-referencing the "concerns" topics against the quantitative Responsible/High-risk
label found the topic most associated with language about eroding independent problem-solving
skewed further toward the High-risk group (44.7%) than the other three concern topics (35.0–37.3%)
— a coherent, if modest, convergence between the qualitative and quantitative sides of the design.

## 7. Recommendations for Higher Education Practice

Grounded in the quantitative and qualitative findings above, and directly responsive to the
studentship brief's framing around evidence-based guidance for responsible integration:

- **Target verification behaviour, not usage frequency, in any intervention.** Usage hours
  differ between Responsible and High-risk groups (Section 5), but verification is the construct
  most tightly coupled to the RAI and to literacy — suggesting interventions should teach
  *how to check AI output* rather than simply discouraging use.
- **Treat literacy as a buffer, not an afterthought.** Literacy's role as a positive predictor of
  verification (β = 0.376) suggests structured AI-literacy content (failure modes, hallucination,
  confident-but-wrong answers) may do more to protect against dependence-driven verification
  decline than blanket-restriction policy.
- **Clarify module-level policy explicitly.** Both the Integrity construct's literature grounding
  and the qualitative "unclear policy" theme point to institutional ambiguity, not just individual
  behaviour, as a risk factor — an intervention target orthogonal to anything about the student.
- A prototype of this logic exists in `dashboard/streamlit_app.py`'s individualised
  recommendation function, which maps a student's construct profile to specific, actionable
  guidance — a lightweight demonstration of the "designing interventions" scope named in the
  studentship brief, not a validated intervention in itself.

## 8. Exploratory Supporting Analysis: Predicting Responsible Use

This section is deliberately placed after the study's core quantitative and qualitative findings,
and framed as a secondary, exploratory question rather than the project's central contribution:
**to what extent can responsible vs. high-risk GenAI use be predicted from behavioural and
demographic variables alone, and which variables matter most?**

Responsible vs. High-risk was predicted from **behavioural and demographic features only**
(hours/week, tool count, task count, resource usage, confidence score, social score, year,
discipline, GPA band, module policy awareness) — explicitly excluding dependence, verification,
integrity, literacy, and RAI itself, since those constitute the label.

| Model | Test Acc. | Precision | Recall | F1 | ROC-AUC | 5-fold CV Acc. |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.610 | 0.637 | 0.810 | 0.713 | 0.678 | 0.631 ± 0.044 |
| Random Forest | 0.571 | 0.600 | 0.857 | 0.706 | 0.619 | 0.602 ± 0.046 |

Modest accuracy (0.57–0.63) is the expected result for predicting a noisy, self-report behavioural
label, and is not itself a finding of interest — a much higher accuracy here would be more
suggestive of leakage than genuine signal. The result worth reporting is the **feature-importance
ranking** from SHAP on the Random Forest: `hours_per_week` dominates (mean |SHAP| = 0.065, ~2.7×
the next-largest feature, `social_score` = 0.024), consistent with the independent t-test finding
in Section 5. This exploratory stage therefore corroborates, rather than independently
establishes, usage intensity as the most behaviourally legible risk marker — its role is
interpretability support for the main hypothesis-testing findings, not a predictive claim in its
own right. Full model diagnostics are in `ml/ml_results.json` and `explainability/shap_results.json`
for completeness, but are not treated as headline results.

## 9. Limitations

- **Synthetic data.** All results describe simulated respondents generated from a documented,
  multi-factor latent-variable model, not real students. Real distributional properties,
  non-linearities, and confounds are unknown until genuine data is collected.
- **Self-report bias.** Even on real data, all constructs rely on students' self-assessment,
  subject to social-desirability bias — particularly plausible for integrity-related items.
- **Convenience sampling (planned).** Real data collection is expected to draw on accessible
  networks, not a random sample, limiting generalisability.
- **Cross-sectional design; no causal inference.** As specified in the source brief, this is a
  single-timepoint design. Neither the hypothesis tests, the path analysis, nor the exploratory
  classifiers support causal interpretation.
- **RAI weights are theory-informed, not empirically optimised** — a deliberate choice (Section
  4.2), defended by, not replaced with, the alternative-weighting robustness check.
- **Regression-based path model, not full SEM** — no latent measurement model, no simultaneous
  estimation, no fit indices (CFI, RMSEA). See Section 7 [next] on why this is left as future
  work rather than run on synthetic data now.
- **NMF instead of transformer-based embeddings** for topic discovery, and **no real interview
  data**, so the qualitative stage demonstrates a methodology, not genuine thematic findings.
- **Two-item Likert subscales** (Social, Literacy) show lower reliability (α = 0.63, 0.66) — a
  concrete instrument-revision target.

## 10. Future Work

The studentship brief specifies a broader research programme than any single prototype study can
demonstrate. The following are intentionally **not** attempted here, and are named explicitly
rather than implied to be complete:

- **Full structural equation modelling on real data.** Fitting true latent-variable SEM (e.g.,
  via `semopy` or R/`lavaan`) on this synthetic dataset would very likely show an artificially
  excellent fit, since the data-generating process and any hypothesised measurement model would be
  circularly related — a genuine test of model fit requires real response variance the synthetic
  generator cannot honestly provide. SEM is therefore deferred to real data, not attempted here as
  a checkbox.
- **Integration of institutional module-level data** (assessment type, module GenAI policy, actual
  grades rather than self-reported GPA bands) — named in the brief as a distinct data source
  alongside surveys and interviews.
- **Interview-based qualitative research**, with real transcripts, multiple coders, and proper
  credibility/dependability checks — the synthetic thematic-analysis stage (Section 6) is a
  methodology rehearsal, not a substitute.
- **Designing and evaluating an AI-literacy intervention**, following the brief's "may involve
  designing and testing interventions" scope, using a pre/post design building on the
  recommendation logic prototyped in Section 7.
- Extending the Social and Literacy subscales beyond two items to improve reliability before live
  deployment.

## 11. Conclusion

This study proposes and pilots a coherent mixed-methods research design — a literature-grounded
instrument, a justified composite index, hypothesis-driven quantitative analysis, a two-stage
qualitative methodology, and a clearly secondary exploratory ML component — for examining
responsible GenAI use in higher education. The emphasis throughout has been on research design
integrity: constructs traceable to specific prior literature, an index whose weighting is defended
rather than assumed, honest reporting of modest and null results alongside significant ones, and
explicit acknowledgement of what remains for real data and a funded research programme to
establish. The pipeline is ready to be re-run, unmodified, once real survey responses replace the
synthetic dataset.
