"""
build_features.py
Cleans the raw synthetic survey and builds composite construct scores +
the Responsible AI Index (RAI), used downstream by statistics/ and ml/.
"""
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
raw = pd.read_csv(ROOT / "dataset" / "survey_responses_synthetic.csv")

df = raw.copy()

# --- basic cleaning ---
df = df.drop_duplicates(subset="response_id")
df = df[(df["hours_per_week"] >= 0) & (df["hours_per_week"] <= 40)]
likert_cols = [c for c in df.columns if c.startswith("C") and c[1].isdigit()]
for c in likert_cols:
    df = df[df[c].between(1, 5)]

# --- composite construct scores ---
df["confidence_score"] = df[["C1_confidence_assignments", "C2_confidence_understanding",
                              "C3_confidence_anxiety_reduction"]].mean(axis=1)
df["dependence_score"] = df[["C4_dependence_couldsolve", "C5_dependence_startassignment",
                              "C6_dependence_askAIfirst"]].mean(axis=1)
df["verification_score"] = df[["C7_verification_checkaccuracy", "C8_verification_crosscheck",
                                "C9_verification_detecterror"]].mean(axis=1)
df["integrity_score"] = df[["C10_integrity_dishonesty", "C11_integrity_policyclarity",
                             "C12_integrity_disclosurecomfort"]].mean(axis=1)
df["social_score"] = df[["C13_social_reducedcollab", "C14_social_belonging"]].mean(axis=1)
df["literacy_score"] = df[["C15_literacy_evaluatelimits", "C16_literacy_formalguidance"]].mean(axis=1)

# --- Responsible AI Index (RAI), 0-100 ---
# Weighted composite: verification + integrity + literacy (positive),
# dependence (negative). Weights chosen a priori based on conceptual
# importance (verification & integrity weighted highest as core markers
# of responsible use); documented in statistics/responsible_ai_index.md
def scale_0_100(s):
    return (s - 1) / 4 * 100  # Likert 1-5 -> 0-100

rai = (
    0.30 * scale_0_100(df["verification_score"]) +
    0.25 * scale_0_100(df["integrity_score"]) +
    0.20 * scale_0_100(df["literacy_score"]) +
    0.25 * (100 - scale_0_100(df["dependence_score"]))  # inverted
)
df["responsible_ai_index"] = rai.round(1)

# Binary label for classification: top ~60% = Responsible, bottom ~40% = High-risk
threshold = df["responsible_ai_index"].quantile(0.40)
df["responsible_use_label"] = np.where(df["responsible_ai_index"] >= threshold,
                                        "Responsible", "High-risk")

# n_tools used (parsed)
df["n_tools_used"] = df["tools_used"].apply(lambda x: len(str(x).split(",")))
df["n_tasks"] = df["tasks_used_for"].apply(lambda x: len(str(x).split(",")))

out_path = ROOT / "dataset" / "survey_processed.csv"
df.to_csv(out_path, index=False)
print(f"Processed dataset saved: {out_path}  |  n={len(df)}")
print(df["responsible_use_label"].value_counts())
print("\nRAI threshold (40th percentile):", round(threshold, 2))
print(df[["confidence_score","dependence_score","verification_score",
          "integrity_score","social_score","literacy_score",
          "responsible_ai_index"]].describe().round(2))
