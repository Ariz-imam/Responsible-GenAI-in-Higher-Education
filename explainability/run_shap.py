"""
run_shap.py
Explain the Random Forest classifier's predictions of Responsible vs
High-risk GenAI use using SHAP (TreeExplainer).
"""
import pandas as pd
import numpy as np
import json
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).parent.parent
model = joblib.load(ROOT / "ml" / "random_forest_model.joblib")
data = pd.read_csv(ROOT / "ml" / "model_input_features.csv")
X = data.drop(columns=["label"])
y = data["label"]

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# shap_values shape handling (binary classification -> list or 3D array depending on version)
if isinstance(shap_values, list):
    sv = shap_values[1]  # class 1 = Responsible
elif shap_values.ndim == 3:
    sv = shap_values[:, :, 1]
else:
    sv = shap_values

mean_abs_shap = np.abs(sv).mean(axis=0)
importance = pd.Series(mean_abs_shap, index=X.columns).sort_values(ascending=False)
importance.to_csv(ROOT / "explainability" / "feature_importance_shap.csv", header=["mean_abs_shap"])

# Summary plot
plt.figure()
shap.summary_plot(sv, X, show=False, plot_size=(9, 6))
plt.tight_layout()
plt.savefig(ROOT / "figures" / "shap_summary.png", dpi=150)
plt.close()

# Bar plot of top features
plt.figure(figsize=(8, 5))
importance.head(10).sort_values().plot(kind="barh", color="#3b6ea5")
plt.xlabel("Mean |SHAP value|")
plt.title("Top 10 Features Driving Responsible-Use Classification")
plt.tight_layout()
plt.savefig(ROOT / "figures" / "shap_top_features.png", dpi=150)
plt.close()

result = {
    "top_10_features": importance.head(10).round(4).to_dict(),
    "interpretation_note": (
        "SHAP values computed on the Random Forest classifier trained on "
        "behavioural/demographic features only (dependence, verification, "
        "integrity, literacy, and RAI excluded to prevent leakage, since "
        "the label is derived from them). Values represent each feature's "
        "average contribution magnitude to pushing a prediction toward "
        "'Responsible' vs 'High-risk'."
    )
}
with open(ROOT / "explainability" / "shap_results.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
