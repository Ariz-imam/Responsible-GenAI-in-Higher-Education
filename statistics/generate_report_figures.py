"""
generate_report_figures.py
Static matplotlib/seaborn figures for the README and IEEE report.
"""
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).parent.parent
df = pd.read_csv(ROOT / "dataset" / "survey_with_topics.csv")
FIG = ROOT / "figures"

sns.set_theme(style="whitegrid", font_scale=1.0)

# 1. Correlation heatmap
score_cols = ["confidence_score", "dependence_score", "verification_score",
              "integrity_score", "social_score", "literacy_score",
              "hours_per_week", "responsible_ai_index"]
corr = df[score_cols].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1)
plt.title("Correlation Matrix — Construct Scores")
plt.tight_layout()
plt.savefig(FIG / "correlation_heatmap.png", dpi=150)
plt.close()

# 2. RAI distribution
plt.figure(figsize=(7, 5))
sns.histplot(df["responsible_ai_index"], bins=30, kde=True, color="#3b6ea5")
plt.axvline(df["responsible_ai_index"].median(), color="red", linestyle="--", label="Median")
plt.title("Distribution of Responsible AI Index (RAI)")
plt.xlabel("RAI (0-100)")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "rai_distribution.png", dpi=150)
plt.close()

# 3. RAI by discipline
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="discipline", y="responsible_ai_index", palette="Set2")
plt.xticks(rotation=20)
plt.title("Responsible AI Index by Discipline")
plt.tight_layout()
plt.savefig(FIG / "rai_by_discipline.png", dpi=150)
plt.close()

# 4. Cluster scatter (matplotlib static version)
plt.figure(figsize=(7, 6))
sns.scatterplot(data=df, x="pca1", y="pca2", hue="usage_cluster", palette="Set1", alpha=0.7)
plt.title("PCA Projection of Usage-Behaviour Clusters")
plt.tight_layout()
plt.savefig(FIG / "cluster_pca_scatter.png", dpi=150)
plt.close()

# 5. Dependence vs Verification scatter (illustrates negative path coefficient)
plt.figure(figsize=(7, 6))
sns.regplot(data=df, x="dependence_score", y="verification_score",
            scatter_kws={"alpha": 0.4}, line_kws={"color": "red"})
plt.title("Dependence vs. Verification Behaviour")
plt.tight_layout()
plt.savefig(FIG / "dependence_vs_verification.png", dpi=150)
plt.close()

print("Report figures saved to", FIG)
print([p.name for p in FIG.glob("*.png")])
