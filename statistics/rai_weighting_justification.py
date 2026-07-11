"""
rai_weighting_justification.py
================================================================
Addresses the methodological question: is the Responsible-AI Index (RAI)
weighting scheme defensible, or arbitrary?

RAI = 0.30*Verification + 0.25*Integrity + 0.20*Literacy + 0.25*(100-Dependence)

This is a THEORY-INFORMED composite, not a statistically-optimized score:
weights reflect the relative emphasis given to verification behaviour and
academic integrity in the source literature on responsible/critical GenAI
use (see report/research_report.md, Related Work), rather than being fit to
maximise variance explained or predictive power. That is a deliberate
choice -- an empirically-optimised weighting (e.g. from PCA loadings) would
make the index a description of *this particular sample's* covariance
structure, which is the wrong target for an index meant to travel across
cohorts and (eventually) real data.

This script does NOT propose changing the index. It runs a robustness
check: does the a priori index rank students similarly to two alternative,
purely data-driven weighting schemes? High agreement would suggest the a
priori weights are not doing idiosyncratic work; low agreement would be a
genuine limitation to flag.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from scipy.stats import spearmanr
import json

BASE = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE / "dataset" / "survey_processed.csv")
REPORT = BASE / "report"

construct_cols = ["verification_score", "integrity_score", "literacy_score", "dependence_score"]
sub = df[construct_cols].copy()
sub["non_dependence_score"] = 6 - sub["dependence_score"]

norm = lambda s: (s - 1) / 4.0 * 100  # 1-5 -> 0-100

# a priori (theory-informed) index -- as already computed in build_features.py
rai_apriori = df["responsible_ai_index"]

# alternative 1: equal weights across the four facets
rai_equal = (norm(sub["verification_score"]) + norm(sub["integrity_score"]) +
             norm(sub["literacy_score"]) + norm(sub["non_dependence_score"])) / 4.0

# alternative 2: PCA-derived weights (first principal component of the four
# facets, sign-aligned so higher = more responsible)
X = sub[["verification_score", "integrity_score", "literacy_score", "non_dependence_score"]].values
Xc = (X - X.mean(axis=0)) / X.std(axis=0)
pca = PCA(n_components=1)
pc1 = pca.fit_transform(Xc).flatten()
if np.corrcoef(pc1, rai_apriori)[0, 1] < 0:
    pc1 = -pc1
rai_pca = (pc1 - pc1.min()) / (pc1.max() - pc1.min()) * 100

results = {
    "spearman_apriori_vs_equal": round(spearmanr(rai_apriori, rai_equal).correlation, 3),
    "spearman_apriori_vs_pca": round(spearmanr(rai_apriori, rai_pca).correlation, 3),
    "pca_explained_variance_ratio_pc1": round(pca.explained_variance_ratio_[0], 3),
    "pca_loadings": dict(zip(
        ["verification_score", "integrity_score", "literacy_score", "non_dependence_score"],
        np.round(pca.components_[0], 3).tolist()
    )),
    "interpretation": (
        "High rank agreement (Spearman) between the a priori weighted index and "
        "both the equal-weight and PCA-derived alternatives would indicate the "
        "theory-informed weights are not producing an idiosyncratic ranking. "
        "The PCA loadings also show whether the four facets are roughly "
        "equally informative in this sample or whether one dominates."
    )
}

with open(REPORT / "rai_weighting_justification.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
