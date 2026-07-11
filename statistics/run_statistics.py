"""
run_statistics.py
Reliability analysis (Cronbach's alpha), correlation analysis,
hypothesis testing (discipline/year group comparisons), and a
Sequential Path Analysis (sequential regression approximation of SEM,
since full lavaan-style SEM needs R; this uses statsmodels to
approximate the measurement + structural paths described in the
project brief: usage -> dependence -> verification -> confidence).
"""
import pandas as pd
import numpy as np
import pingouin as pg
from scipy import stats
import statsmodels.api as sm
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
df = pd.read_csv(ROOT / "dataset" / "survey_processed.csv")
results = {}

# ------------------------------------------------------------------
# 1. Reliability analysis (Cronbach's alpha per construct)
# ------------------------------------------------------------------
construct_items = {
    "confidence": ["C1_confidence_assignments", "C2_confidence_understanding", "C3_confidence_anxiety_reduction"],
    "dependence": ["C4_dependence_couldsolve", "C5_dependence_startassignment", "C6_dependence_askAIfirst"],
    "verification": ["C7_verification_checkaccuracy", "C8_verification_crosscheck", "C9_verification_detecterror"],
    "integrity": ["C10_integrity_dishonesty", "C11_integrity_policyclarity", "C12_integrity_disclosurecomfort"],
    "social": ["C13_social_reducedcollab", "C14_social_belonging"],
    "literacy": ["C15_literacy_evaluatelimits", "C16_literacy_formalguidance"],
}
alpha_results = {}
for name, items in construct_items.items():
    alpha = pg.cronbach_alpha(data=df[items])
    alpha_results[name] = {"alpha": round(float(alpha[0]), 3), "ci95": [round(x,3) for x in alpha[1]], "n_items": len(items)}
results["cronbach_alpha"] = alpha_results

# ------------------------------------------------------------------
# 2. Correlation analysis (construct scores)
# ------------------------------------------------------------------
score_cols = ["confidence_score", "dependence_score", "verification_score",
              "integrity_score", "social_score", "literacy_score",
              "hours_per_week", "responsible_ai_index"]
corr = df[score_cols].corr(method="pearson").round(3)
corr.to_csv(ROOT / "statistics" / "correlation_matrix.csv")
results["correlation_highlights"] = {
    "dependence_vs_verification": round(df["dependence_score"].corr(df["verification_score"]), 3),
    "literacy_vs_verification": round(df["literacy_score"].corr(df["verification_score"]), 3),
    "dependence_vs_social": round(df["dependence_score"].corr(df["social_score"]), 3),
    "hours_vs_dependence": round(df["hours_per_week"].corr(df["dependence_score"]), 3),
    "verification_vs_RAI": round(df["verification_score"].corr(df["responsible_ai_index"]), 3),
}

# ------------------------------------------------------------------
# 3. Hypothesis testing
# ------------------------------------------------------------------
# H1: Dependence differs by year of study (ANOVA)
groups = [g["dependence_score"].values for _, g in df.groupby("year_of_study")]
f_stat, p_val = stats.f_oneway(*groups)
results["anova_dependence_by_year"] = {"F": round(float(f_stat), 3), "p": round(float(p_val), 4)}

# H2: Verification differs by discipline (ANOVA)
groups2 = [g["verification_score"].values for _, g in df.groupby("discipline")]
f2, p2 = stats.f_oneway(*groups2)
results["anova_verification_by_discipline"] = {"F": round(float(f2), 3), "p": round(float(p2), 4)}

# H3: Independent t-test — Responsible vs High-risk groups differ in hours/week
resp = df[df.responsible_use_label == "Responsible"]["hours_per_week"]
risk = df[df.responsible_use_label == "High-risk"]["hours_per_week"]
t_stat, p_t = stats.ttest_ind(resp, risk, equal_var=False)
results["ttest_hours_by_riskgroup"] = {"t": round(float(t_stat), 3), "p": round(float(p_t), 4),
                                        "mean_responsible": round(resp.mean(), 2),
                                        "mean_highrisk": round(risk.mean(), 2)}

# ------------------------------------------------------------------
# 4. Sequential Path Analysis: sequential path model
# usage_hours -> dependence -> verification -> confidence
# (approximated via chained OLS regressions; a full SEM with latent
# variables would be fit in R/lavaan or Python semopy on real data)
# ------------------------------------------------------------------
def fit_path(y, X_cols, data):
    X = sm.add_constant(data[X_cols])
    model = sm.OLS(data[y], X).fit()
    return {
        "target": y,
        "predictors": X_cols,
        "coefficients": {k: round(v, 3) for k, v in model.params.items()},
        "p_values": {k: round(v, 4) for k, v in model.pvalues.items()},
        "r_squared": round(model.rsquared, 3),
    }

path1 = fit_path("dependence_score", ["hours_per_week"], df)
path2 = fit_path("verification_score", ["dependence_score", "literacy_score"], df)
path3 = fit_path("confidence_score", ["verification_score", "dependence_score"], df)
path4 = fit_path("resource_usage_per_week", ["dependence_score", "verification_score", "social_score"], df)
results["path_analysis_results"] = {
    "path1_hours_to_dependence": path1,
    "path2_dependence_literacy_to_verification": path2,
    "path3_verification_dependence_to_confidence": path3,
    "path4_external_validation_resource_usage": path4,
}

with open(ROOT / "statistics" / "statistics_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
