"""
Credit Card Fraud Detection
Anomaly detection using Isolation Forest and XGBoost with SMOTE balancing.
"""
import os
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///C:/mlflow_runs/mlflow.db"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import mlflow
from mlflow.tracking import MlflowClient

# ── Config ────────────────────────────────────────────────────────────────────

plt.rcParams["figure.figsize"] = (14, 8)
RANDOM_SEED = 42
LABELS = ["Normal", "Fraud"]

# ── Auto-restore deleted experiment ──────────────────────────────────────────

client = MlflowClient()
exp = client.get_experiment_by_name("Credit Card Fraud Detection")
if exp and exp.lifecycle_stage == "deleted":
    client.restore_experiment(exp.experiment_id)

mlflow.set_experiment("Credit Card Fraud Detection")

# ── Load Data ─────────────────────────────────────────────────────────────────

data = pd.read_csv("creditcard.csv")
print("Shape:", data.shape)
print("Missing Values?", data.isnull().values.any())
data.info()

# ── Class Distribution ────────────────────────────────────────────────────────

count_classes = data["Class"].value_counts(sort=True)
count_classes.plot(kind="bar", rot=0)
plt.title("Transaction Class Distribution")
plt.xticks(range(2), LABELS)
plt.xlabel("Class")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("plots/class_distribution.png"); plt.close()

# ── Fraud vs Normal Statistics ────────────────────────────────────────────────

fraud  = data[data["Class"] == 1]
normal = data[data["Class"] == 0]

print("Fraud Shape :", fraud.shape)
print("Normal Shape:", normal.shape)
print("\nFraud Amount Stats\n",  fraud.Amount.describe())
print("\nNormal Amount Stats\n", normal.Amount.describe())

# ── Amount Histogram ──────────────────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
fig.suptitle("Amount per Transaction by Class")
bins = 50
ax1.hist(fraud.Amount,  bins=bins); ax1.set_title("Fraud")
ax2.hist(normal.Amount, bins=bins); ax2.set_title("Normal")
plt.xlabel("Amount ($)")
plt.ylabel("Number of Transactions")
plt.xlim((0, 20000))
plt.yscale("log")
plt.tight_layout()
plt.savefig("plots/amount_histogram.png"); plt.close()

# ── Time vs Amount ────────────────────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
fig.suptitle("Time of Transaction vs Amount by Class")
ax1.scatter(fraud.Time,  fraud.Amount,  s=1); ax1.set_title("Fraud")
ax2.scatter(normal.Time, normal.Amount, s=1); ax2.set_title("Normal")
plt.xlabel("Time (Seconds)")
plt.ylabel("Amount")
plt.tight_layout()
plt.savefig("plots/time_vs_amount.png"); plt.close()

# ── Prepare Dataset ───────────────────────────────────────────────────────────

data1 = data.sample(frac=1, random_state=1)
fraud_all     = data1[data1["Class"] == 1]
valid_all     = data1[data1["Class"] == 0]
outlier_fraction = len(fraud_all) / float(len(valid_all))

print(f"Outlier Fraction : {outlier_fraction:.4f}")
print(f"Fraud Cases      : {len(fraud_all)}")
print(f"Valid Cases      : {len(valid_all)}")

# ── Correlation Heatmap ───────────────────────────────────────────────────────

plt.figure(figsize=(20, 20))
sns.heatmap(data1.corr(), annot=True, cmap="RdYlGn", fmt=".1f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png"); plt.close()

# ── Features & Target ─────────────────────────────────────────────────────────

feature_cols = [c for c in data1.columns if c != "Class"]
X = data1[feature_cols]
Y = data1["Class"]

print("X Shape:", X.shape)
print("Y Shape:", Y.shape)

# ── Train / Test Split ────────────────────────────────────────────────────────

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=RANDOM_SEED, stratify=Y
)
print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")

# ── SMOTE — Balance Training Data ─────────────────────────────────────────────

sm = SMOTE(random_state=RANDOM_SEED)
X_train_sm, Y_train_sm = sm.fit_resample(X_train, Y_train)

print("Before SMOTE:\n", Y_train.value_counts())
print("\nAfter  SMOTE:\n", Y_train_sm.value_counts())

# ── Model 1: Isolation Forest ─────────────────────────────────────────────────

rng = np.random.RandomState(RANDOM_SEED)
iso_params = dict(n_estimators=100, max_samples=len(X_train), contamination=outlier_fraction)
iso_model  = IsolationForest(**iso_params, random_state=rng, verbose=0)

with mlflow.start_run(run_name="Isolation_Forest"):
    iso_model.fit(X_train)
    iso_pred     = np.where(iso_model.predict(X_test) == 1, 0, 1)
    iso_errors   = (iso_pred != Y_test).sum()
    iso_accuracy = accuracy_score(Y_test, iso_pred)

    mlflow.log_params({
        "n_estimators"  : iso_params["n_estimators"],
        "contamination" : round(iso_params["contamination"], 4),
        "max_samples"   : iso_params["max_samples"],
    })
    mlflow.log_metrics({
        "accuracy"  : iso_accuracy,
        "precision" : precision_score(Y_test, iso_pred),
        "recall"    : recall_score(Y_test, iso_pred),
        "f1"        : f1_score(Y_test, iso_pred),
        "errors"    : int(iso_errors),
    })

    print("\n" + "=" * 60)
    print("Isolation Forest")
    print("=" * 60)
    print(f"Errors   : {iso_errors}")
    print(f"Accuracy : {iso_accuracy:.4f}")
    print(classification_report(Y_test, iso_pred, target_names=LABELS))

# ── Model 2: XGBoost ──────────────────────────────────────────────────────────

xgb_params = dict(n_estimators=200, max_depth=6, learning_rate=0.1)
xgb_model  = XGBClassifier(**xgb_params, random_state=RANDOM_SEED, eval_metric="logloss")

with mlflow.start_run(run_name="XGBoost"):
    xgb_model.fit(X_train_sm, Y_train_sm)
    xgb_pred     = xgb_model.predict(X_test)
    xgb_errors   = (xgb_pred != Y_test).sum()
    xgb_accuracy = accuracy_score(Y_test, xgb_pred)

    mlflow.log_params({
        "n_estimators" : xgb_params["n_estimators"],
        "max_depth"    : xgb_params["max_depth"],
        "learning_rate": xgb_params["learning_rate"],
        "smote"        : True,
    })
    mlflow.log_metrics({
        "accuracy"  : xgb_accuracy,
        "precision" : precision_score(Y_test, xgb_pred),
        "recall"    : recall_score(Y_test, xgb_pred),
        "f1"        : f1_score(Y_test, xgb_pred),
        "errors"    : int(xgb_errors),
    })

    print("\n" + "=" * 60)
    print("XGBoost")
    print("=" * 60)
    print(f"Errors   : {xgb_errors}")
    print(f"Accuracy : {xgb_accuracy:.4f}")
    print(classification_report(Y_test, xgb_pred, target_names=LABELS))

# ── Model Comparison ──────────────────────────────────────────────────────────

print(f"\n{'Model':<20} {'Accuracy':>10} {'Errors':>8}")
print("-" * 40)
print(f"{'Isolation Forest':<20} {iso_accuracy:>10.4f} {iso_errors:>8}")
print(f"{'XGBoost':<20} {xgb_accuracy:>10.4f} {xgb_errors:>8}")

best_name = "Isolation Forest" if iso_accuracy >= xgb_accuracy else "XGBoost"
print(f"\nBest Model: {best_name}")