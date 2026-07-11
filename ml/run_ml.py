"""
run_ml.py
1) Unsupervised: K-Means clustering of students into usage-behaviour profiles.
2) Supervised: classify Responsible vs High-risk GenAI use from behavioural +
   Likert features (excluding the RAI itself and its direct components to
   avoid leakage — see feature list below).
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              confusion_matrix, roc_auc_score, classification_report)
import joblib

ROOT = Path(__file__).parent.parent
df = pd.read_csv(ROOT / "dataset" / "survey_processed.csv")
results = {}

# ------------------------------------------------------------------
# 1. Clustering: usage behaviour profiles
# ------------------------------------------------------------------
cluster_features = ["hours_per_week", "n_tools_used", "n_tasks",
                     "confidence_score", "dependence_score", "verification_score"]
X_clust = StandardScaler().fit_transform(df[cluster_features])

best_k, best_score = 3, -1
from sklearn.metrics import silhouette_score
sil_scores = {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_clust)
    sil = silhouette_score(X_clust, km.labels_)
    sil_scores[k] = round(float(sil), 3)
    if sil > best_score:
        best_k, best_score = k, sil

km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(X_clust)
df["usage_cluster"] = km_final.labels_
results["clustering"] = {
    "silhouette_by_k": sil_scores,
    "chosen_k": best_k,
    "chosen_silhouette": round(best_score, 3),
    "cluster_sizes": df["usage_cluster"].value_counts().sort_index().to_dict(),
}

# profile each cluster
cluster_profile = df.groupby("usage_cluster")[cluster_features].mean().round(2)
cluster_profile.to_csv(ROOT / "ml" / "cluster_profiles.csv")
results["cluster_profiles"] = cluster_profile.to_dict(orient="index")

# PCA for 2D visualization
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_clust)
df["pca1"], df["pca2"] = coords[:, 0], coords[:, 1]
df[["response_id", "usage_cluster", "pca1", "pca2"]].to_csv(ROOT / "ml" / "cluster_pca_coords.csv", index=False)

# ------------------------------------------------------------------
# 2. Classification: Responsible vs High-risk
#    IMPORTANT: exclude verification_score, integrity_score, literacy_score,
#    dependence_score, responsible_ai_index — these directly constitute the
#    label (leakage). Use only independent behavioural/demographic features.
# ------------------------------------------------------------------
feature_cols_numeric = ["hours_per_week", "n_tools_used", "n_tasks",
                         "resource_usage_per_week", "confidence_score", "social_score"]
feature_cols_cat = ["year_of_study", "discipline", "gpa_band", "study_mode", "module_has_genai_policy"]

X = df[feature_cols_numeric + feature_cols_cat].copy()
X = pd.get_dummies(X, columns=feature_cols_cat, drop_first=True)
y = LabelEncoder().fit_transform(df["responsible_use_label"])  # High-risk=0, Responsible=1

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,
                                                      random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42),
}

model_results = {}
fitted_models = {}
for name, model in models.items():
    if name == "logistic_regression":
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)
        proba = model.predict_proba(X_test_s)[:, 1]
        cv = cross_val_score(model, StandardScaler().fit_transform(X), y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        cv = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))

    acc = accuracy_score(y_test, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary")
    auc = roc_auc_score(y_test, proba)
    cm = confusion_matrix(y_test, preds).tolist()

    model_results[name] = {
        "test_accuracy": round(float(acc), 3),
        "precision": round(float(prec), 3),
        "recall": round(float(rec), 3),
        "f1": round(float(f1), 3),
        "roc_auc": round(float(auc), 3),
        "confusion_matrix": cm,
        "cv_5fold_accuracy_mean": round(float(cv.mean()), 3),
        "cv_5fold_accuracy_std": round(float(cv.std()), 3),
    }
    fitted_models[name] = model

results["classification"] = model_results
results["classification_feature_note"] = (
    "Features exclude dependence/verification/integrity/literacy scores and "
    "the RAI itself to avoid label leakage, since the label is derived from "
    "those constructs. Only behavioural (hours, tools, tasks, resource use), "
    "confidence, social score, and demographic features are used as predictors."
)

# Save models + processed df with cluster labels
joblib.dump(fitted_models["random_forest"], ROOT / "ml" / "random_forest_model.joblib")
joblib.dump(fitted_models["logistic_regression"], ROOT / "ml" / "logistic_regression_model.joblib")
joblib.dump(scaler, ROOT / "ml" / "scaler.joblib")
X.assign(label=y).to_csv(ROOT / "ml" / "model_input_features.csv", index=False)
df.to_csv(ROOT / "dataset" / "survey_with_clusters.csv", index=False)

with open(ROOT / "ml" / "ml_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps({"clustering": results["clustering"], "classification": results["classification"]}, indent=2))
