"""Customer churn prediction — Telco Customer Churn dataset.

Predicts whether a customer will leave (churn) from their contract,
services, tenure and charges. Two models are compared: logistic
regression and random forest.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

os.makedirs("charts", exist_ok=True)

# Load the data
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Clean TotalCharges. It is blank for 11 customers who have just joined
# (tenure 0) and have not been charged yet, so 0 is the correct value.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

# Target: 1 = churned, 0 = stayed
df["Churn"] = (df["Churn"] == "Yes").astype(int)

customer_ids = df["customerID"]
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]

# One-hot encode the categorical columns. The target is not used here,
# so no information about churn leaks into the features.
cat_cols = X.select_dtypes(include="object").columns.tolist()
X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

# Split into training and test sets, keeping the churn rate the same
# in both (stratified split)
X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
    X, y, customer_ids, test_size=0.20, random_state=42, stratify=y
)

# Scale the three continuous features for logistic regression, fitting
# the scaler on the training set only. The random forest does not need it.
numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric] = scaler.fit_transform(X_train[numeric])
X_test_scaled[numeric] = scaler.transform(X_test[numeric])

# Train both models
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

forest = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
forest.fit(X_train, y_train)


def evaluate(model, X_eval, name):
    """Score a model on the test set and return its metrics."""
    pred = model.predict(X_eval)
    prob = model.predict_proba(X_eval)[:, 1]
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, prob),
        "confusion_matrix": confusion_matrix(y_test, pred),
        "prob": prob,
    }


results = [
    evaluate(log_reg, X_test_scaled, "Logistic regression"),
    evaluate(forest, X_test, "Random forest"),
]

# Print the results
print(f"Customers: {len(df):,}  |  Churn rate: {y.mean():.1%}")
print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}\n")
print(f"{'Model':<20} {'Accuracy':>8} {'Precision':>9} {'Recall':>7} {'F1':>6} {'ROC-AUC':>7}")
for r in results:
    print(f"{r['model']:<20} {r['accuracy']:>8.3f} {r['precision']:>9.3f} "
          f"{r['recall']:>7.3f} {r['f1']:>6.3f} {r['roc_auc']:>7.3f}")
for r in results:
    print(f"\n{r['model']} confusion matrix "
          f"(rows: actual No / Yes, columns: predicted No / Yes):")
    print(r["confusion_matrix"])

# What drives churn: logistic regression coefficients
coef = pd.Series(log_reg.coef_[0], index=X.columns).sort_values()
print("\nLogistic regression — strongest churn drivers")
print("(positive = pushes churn up, negative = pushes it down)")
print(coef.tail(5).round(3).to_string())
print(coef.head(5).round(3).to_string())

# Random forest feature importance
importance = pd.Series(forest.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)
print("\nRandom forest — most important features")
print(importance.head(10).round(3).to_string())

# ROC curves for both models
plt.figure(figsize=(7, 5))
for r, color in zip(results, ["#14532D", "#E8622C"]):
    fpr, tpr, _ = roc_curve(y_test, r["prob"])
    plt.plot(fpr, tpr, color=color, label=f"{r['model']} (AUC {r['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], color="grey", linestyle="--", label="No skill")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves — churn prediction")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("charts/roc_curve.png", dpi=150)
plt.close()

# Random forest feature importance, top 12
top = importance.head(12).sort_values()
plt.figure(figsize=(8, 5))
plt.barh(top.index, top.values, color="#14532D")
plt.xlabel("Importance")
plt.title("Random forest — most important features")
plt.tight_layout()
plt.savefig("charts/feature_importance.png", dpi=150)
plt.close()

# Confusion matrices for both models
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, r in zip(axes, results):
    cm = r["confusion_matrix"]
    ax.imshow(cm, cmap="Greens")
    ax.set_title(r["model"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No", "Yes"])
    ax.set_yticklabels(["No", "Yes"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13)
plt.tight_layout()
plt.savefig("charts/confusion_matrix.png", dpi=150)
plt.close()

# Save a sample of predictions from the logistic regression model
# (the one this project recommends)
sample = pd.DataFrame({
    "customerID": ids_test.iloc[:200].values,
    "actual_churn": np.where(y_test.iloc[:200].values == 1, "Yes", "No"),
    "predicted_churn": np.where(
        log_reg.predict(X_test_scaled.iloc[:200]) == 1, "Yes", "No"),
    "churn_probability": log_reg.predict_proba(X_test_scaled.iloc[:200])[:, 1].round(3),
})
sample.to_csv("predictions.csv", index=False)
print("\nSaved: charts/roc_curve.png, charts/feature_importance.png, "
      "charts/confusion_matrix.png, predictions.csv")
