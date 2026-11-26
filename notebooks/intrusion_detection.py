# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # UNSW-NB15: normal vs attack, and attack category
#
# **Question.** Can we flag malicious network flows (binary) and name the attack family (9 categories) from flow-level features?
#
# **Data.** Official UNSW-NB15 training and testing sets, combined and re-split with a stratified 80/20 split on `attack_cat`.
# `id` is dropped. `label` and `attack_cat` are targets and never model inputs.
#
# **Models.** LightGBM is the main model (one binary and one class-balanced multiclass). Logistic regression is the binary baseline.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from ids_unsw.data import NORMAL_CLASS, load_dataset
from ids_unsw.features import build_preprocessor, feature_columns
from ids_unsw.train import ATTACK_THRESHOLD, fit_bundle, predict_frame, save_bundle, split

sns.set_theme(style="whitegrid")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW_DIR = ROOT / "data" / "raw"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_PATH = ROOT / "models" / "model.joblib"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Load and clean

# %%
df = load_dataset(RAW_DIR)
print(df.shape)
df.head(3)

# %% [markdown]
# ## 2. EDA: class balance and attack categories

# %%
fig, ax = plt.subplots(figsize=(6, 4))
balance = df["label"].map({0: "Normal", 1: "Attack"}).value_counts()
sns.barplot(x=balance.index, y=balance.values, hue=balance.index, palette="Set2", legend=False, ax=ax)
for i, v in enumerate(balance.values):
    ax.text(i, v, f"{v:,}", ha="center", va="bottom")
ax.set_title("Class balance (all 257,673 flows)")
ax.set_ylabel("Flows")
fig.savefig(FIG_DIR / "class_balance.png", dpi=120, bbox_inches="tight")
plt.show()

# %%
counts = df["attack_cat"].value_counts()
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.barplot(x=counts.values, y=counts.index, hue=counts.index, palette="viridis", legend=False, ax=ax)
for i, v in enumerate(counts.values):
    ax.text(v, i, f" {v:,}", va="center")
ax.set_xscale("log")
ax.set_title("Flows per category (log scale)")
ax.set_xlabel("Flows (log)")
ax.set_ylabel("")
fig.savefig(FIG_DIR / "attack_category_counts.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# Worms (174 flows) and Shellcode (1,511) are rare. Macro-F1 and per-class recall show whether the model handles them.

# %% [markdown]
# ## 3. Stratified split

# %%
train_df, test_df = split(df)
print(f"train={len(train_df):,}  test={len(test_df):,}")
print(feature_columns(list(df.columns)))

# %% [markdown]
# ## 4. Baseline: logistic regression (binary)

# %%
columns = feature_columns(list(train_df.columns))
baseline = Pipeline(
    [
        ("preprocess", build_preprocessor(columns, scale_numeric=True)),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ]
)
baseline.fit(train_df[columns], train_df["label"])
baseline_prob = baseline.predict_proba(test_df[columns])[:, 1]
baseline_pred = (baseline_prob >= ATTACK_THRESHOLD).astype(int)
print(f"LR macro-F1={f1_score(test_df['label'], baseline_pred, average='macro'):.4f}")

# %% [markdown]
# ## 5. Main model: LightGBM
#
# The multiclass model uses square-root-balanced class weights. Full balancing over-weights the tiny classes (Worms, Backdoor) and lowered macro-F1 in a quick check, so the middle ground is used.

# %%
bundle = fit_bundle(train_df)
save_bundle(bundle, MODEL_PATH)
print(f"Saved model to {MODEL_PATH.relative_to(ROOT)}")

# %%
test_X = test_df[bundle.feature_columns]
pred = predict_frame(bundle, test_X)
prob_attack = pred["probability_attack"].to_numpy()
y_bin = test_df["label"].to_numpy()
y_bin_pred = pred["attack"].astype(int).to_numpy()
y_cat = test_df["attack_cat"].to_numpy()
y_cat_pred = pred["attack_category"].to_numpy()

metrics = pd.DataFrame(
    {
        "Model": ["Logistic regression (baseline)", "LightGBM (main)"],
        "Binary macro-F1": [
            f1_score(y_bin, baseline_pred, average="macro"),
            f1_score(y_bin, y_bin_pred, average="macro"),
        ],
        "Binary PR-AUC": [
            average_precision_score(y_bin, baseline_prob),
            average_precision_score(y_bin, prob_attack),
        ],
        "Binary ROC-AUC": [roc_auc_score(y_bin, baseline_prob), roc_auc_score(y_bin, prob_attack)],
        "Category macro-F1": [np.nan, f1_score(y_cat, y_cat_pred, average="macro")],
    }
)
metrics.round(4)

# %%
report = classification_report(y_cat, y_cat_pred, output_dict=True, zero_division=0)
per_class = pd.DataFrame(report).T.loc[sorted(df["attack_cat"].unique()), ["precision", "recall", "f1-score", "support"]]
per_class.round(3)

# %% [markdown]
# ## 6. Confusion matrix (attack category)

# %%
labels = sorted(df["attack_cat"].unique(), key=lambda c: (c != NORMAL_CLASS, c))
cm = confusion_matrix(y_cat, y_cat_pred, labels=labels, normalize="true")
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=False, ax=ax)
ax.set_xlabel("Predicted category")
ax.set_ylabel("True category")
ax.set_title("Attack category confusion matrix (row-normalised recall)")
fig.savefig(FIG_DIR / "confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Precision-recall curve (binary attack detection)

# %%
fig, ax = plt.subplots(figsize=(6.5, 5))
for name, scores in [("LightGBM", prob_attack), ("Logistic regression", baseline_prob)]:
    precision, recall, _ = precision_recall_curve(y_bin, scores)
    ax.plot(recall, precision, label=f"{name} (PR-AUC={average_precision_score(y_bin, scores):.3f})")
ax.axhline(y_bin.mean(), color="grey", linestyle="--", label="No-skill (attack prevalence)")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-recall curve: attack vs normal (test set)")
ax.legend(loc="lower left")
fig.savefig(FIG_DIR / "precision_recall_curve.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Feature importance (LightGBM binary, gain)

# %%
names = bundle.binary.named_steps["preprocess"].get_feature_names_out()
gain = bundle.binary.named_steps["model"].booster_.feature_importance(importance_type="gain")
importance = pd.Series(gain, index=names).sort_values(ascending=False).head(20)
fig, ax = plt.subplots(figsize=(8, 6))
sns.barplot(x=importance.values / importance.sum(), y=importance.index, hue=importance.index, palette="rocket", legend=False, ax=ax)
ax.set_xlabel("Share of total gain")
ax.set_ylabel("")
ax.set_title("Top 20 features for attack detection (LightGBM gain)")
fig.savefig(FIG_DIR / "feature_importance.png", dpi=120, bbox_inches="tight")
plt.show()
importance.round(0)
