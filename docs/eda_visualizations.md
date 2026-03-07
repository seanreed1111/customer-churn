# Telco Customer Churn — EDA & Visualization Guide

All charts use **seaborn** + **matplotlib** and load data with **polars**.
Run each section independently or sequence them in a notebook.

---

## Setup

```python
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Global style
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

# Load with polars, convert service-column "No X service" → "No"
df = pl.read_csv("data/telco-customer-churn.csv", null_values=[""])

service_cols = [
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
df = df.with_columns([
    pl.col(c).replace({"No phone service": "No", "No internet service": "No"})
    for c in service_cols
])

# Working pandas DataFrame (seaborn expects pandas)
df_pd = df.to_pandas()

numeric_cols     = ["tenure", "MonthlyCharges", "TotalCharges"]
binary_cols      = ["gender", "Partner", "Dependents", "PhoneService",
                    "PaperlessBilling"] + service_cols
nominal_cols     = ["InternetService", "Contract", "PaymentMethod"]
categorical_cols = binary_cols + nominal_cols
```

---

## 1. Target Distribution

**Purpose:** Confirm class imbalance before any modelling.

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Count
sns.countplot(data=df_pd, x="Churn", order=["No", "Yes"],
              palette=["steelblue", "coral"], ax=axes[0])
axes[0].set_title("Churn Count")
for bar in axes[0].patches:
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 30,
                 f"{int(bar.get_height()):,}", ha="center", fontsize=11)

# Proportion
churn_pct = df_pd["Churn"].value_counts(normalize=True).reset_index()
churn_pct.columns = ["Churn", "proportion"]
axes[1].pie(churn_pct["proportion"], labels=churn_pct["Churn"],
            autopct="%1.1f%%", colors=["steelblue", "coral"],
            startangle=90)
axes[1].set_title("Churn Proportion")

plt.suptitle("Target Distribution", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/plots/01_target_distribution.png", dpi=150)
plt.show()
```

**What to look for:** ~73% No / 27% Yes — moderate imbalance. Confirms the need
for `class_weight='balanced'` or `scale_pos_weight`.

---

## 2. Numeric Feature Distributions by Churn

**Purpose:** Spot shifts in numeric distributions between churners and non-churners.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, col in zip(axes, numeric_cols):
    sns.kdeplot(data=df_pd, x=col, hue="Churn",
                hue_order=["No", "Yes"],
                palette={"No": "steelblue", "Yes": "coral"},
                fill=True, alpha=0.4, ax=ax)
    ax.set_title(f"Distribution of {col}")

plt.suptitle("Numeric Features — KDE by Churn", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/plots/02_numeric_kde.png", dpi=150)
plt.show()
```

**What to look for:**
- `tenure`: Churners concentrate at low tenure (new customers churn more).
- `MonthlyCharges`: Churners tend to have higher monthly charges.
- `TotalCharges`: Lower for churners (correlated with short tenure).

---

## 3. Box Plots — Numeric Features vs Churn

**Purpose:** Compare medians and spread; identify outliers per class.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, col in zip(axes, numeric_cols):
    sns.boxplot(data=df_pd, x="Churn", y=col, order=["No", "Yes"],
                palette={"No": "steelblue", "Yes": "coral"},
                width=0.5, ax=ax)
    ax.set_title(f"{col} by Churn")

plt.suptitle("Numeric Features — Box Plots by Churn", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/plots/03_numeric_boxplots.png", dpi=150)
plt.show()
```

---

## 4. Churn Rate by Categorical Feature

**Purpose:** Rank which categories drive the highest churn rate.
A bar chart of the mean of the binary target (`Churn == "Yes"`) per category.

```python
def churn_rate_plot(ax, col):
    rates = (
        df_pd.groupby(col)["Churn"]
        .apply(lambda s: (s == "Yes").mean())
        .reset_index()
        .rename(columns={"Churn": "churn_rate"})
        .sort_values("churn_rate", ascending=False)
    )
    sns.barplot(data=rates, x=col, y="churn_rate", ax=ax,
                palette="rocket_r", order=rates[col])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Churn Rate")
    ax.set_xlabel("")
    ax.set_title(col)
    ax.tick_params(axis="x", rotation=30)
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.0%}", ha="center", fontsize=9)

# --- Binary features (2-per-row) ---
fig, axes = plt.subplots(3, 4, figsize=(18, 12))
axes = axes.flatten()
for ax, col in zip(axes, binary_cols):
    churn_rate_plot(ax, col)
for ax in axes[len(binary_cols):]:
    ax.set_visible(False)

plt.suptitle("Churn Rate by Binary Feature", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/plots/04_binary_churn_rates.png", dpi=150)
plt.show()

# --- Nominal features ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col in zip(axes, nominal_cols):
    churn_rate_plot(ax, col)

plt.suptitle("Churn Rate by Nominal Feature", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("docs/plots/04_nominal_churn_rates.png", dpi=150)
plt.show()
```

**What to look for:**
- `Contract`: Month-to-month customers churn at ~43%; two-year at ~3%.
- `InternetService`: Fiber optic has dramatically higher churn than DSL.
- `PaymentMethod`: Electronic check correlates with high churn.
- Short-tenure customers (`tenure` binned) will show a clear decay curve.

---

## 5. Tenure Buckets vs Churn Rate

**Purpose:** Show how churn risk evolves over a customer's lifetime.

```python
df_pd["tenure_bin"] = pd.cut(df_pd["tenure"], bins=[0, 6, 12, 24, 36, 48, 72],
                              labels=["0-6m", "7-12m", "13-24m",
                                      "25-36m", "37-48m", "49-72m"])

rates = (
    df_pd.groupby("tenure_bin", observed=True)["Churn"]
    .apply(lambda s: (s == "Yes").mean())
    .reset_index()
    .rename(columns={"Churn": "churn_rate"})
)

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=rates, x="tenure_bin", y="churn_rate",
            palette="flare_r", ax=ax)
ax.set_ylim(0, 0.7)
ax.set_xlabel("Tenure Bucket")
ax.set_ylabel("Churn Rate")
ax.set_title("Churn Rate by Tenure Bucket", fontsize=13, fontweight="bold")
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{bar.get_height():.0%}", ha="center")

plt.tight_layout()
plt.savefig("docs/plots/05_tenure_churn_rate.png", dpi=150)
plt.show()
```

---

## 6. Numeric Correlation Heatmap

**Purpose:** Detect multicollinearity between numeric features. High correlation
between `tenure` and `TotalCharges` is expected.

```python
# Encode Churn as 0/1 for correlation
corr_df = df_pd[numeric_cols].copy()
corr_df["Churn"] = (df_pd["Churn"] == "Yes").astype(int)

corr_matrix = corr_df.corr()

fig, ax = plt.subplots(figsize=(7, 5))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))   # upper triangle mask
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, mask=mask, linewidths=0.5,
            vmin=-1, vmax=1, ax=ax)
ax.set_title("Numeric Feature Correlation (with Churn)", fontsize=13, fontweight="bold")

plt.tight_layout()
plt.savefig("docs/plots/06_correlation_heatmap.png", dpi=150)
plt.show()
```

**What to look for:**
- `tenure` ↔ `TotalCharges`: strong positive (~0.83) — multicollinearity risk for linear models.
- `tenure` ↔ `Churn`: negative — longer-tenure customers churn less.
- `MonthlyCharges` ↔ `Churn`: positive — higher charges associate with churn.

---

## 7. Point-Biserial Correlation — All Features vs Churn

**Purpose:** A single ranked chart showing how strongly each feature correlates
with the binary target.

```python
from scipy.stats import pointbiserialr

# Encode everything numerically for correlation
encode_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
df_enc = df_pd.copy()
df_enc["Churn_bin"] = (df_enc["Churn"] == "Yes").astype(int)

# Binary/ordinal cols — simple map
for col in binary_cols + ["SeniorCitizen"]:
    if df_enc[col].dtype == object:
        df_enc[col] = df_enc[col].map(encode_map).fillna(0)

# Nominal cols — encode as category codes (rough ordinal proxy)
for col in nominal_cols:
    df_enc[col] = df_enc[col].astype("category").cat.codes

feature_cols = numeric_cols + binary_cols + ["SeniorCitizen"] + nominal_cols

pb_corrs = {}
for col in feature_cols:
    valid = df_enc[[col, "Churn_bin"]].dropna()
    r, _ = pointbiserialr(valid["Churn_bin"], valid[col])
    pb_corrs[col] = r

pb_df = (pd.Series(pb_corrs)
           .rename("correlation")
           .reset_index()
           .rename(columns={"index": "feature"})
           .sort_values("correlation"))

fig, ax = plt.subplots(figsize=(9, 10))
colors = ["coral" if x > 0 else "steelblue" for x in pb_df["correlation"]]
sns.barplot(data=pb_df, x="correlation", y="feature",
            palette=colors, ax=ax, orient="h")
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_title("Point-Biserial Correlation with Churn\n(red = positive, blue = negative)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Correlation Coefficient")

plt.tight_layout()
plt.savefig("docs/plots/07_pointbiserial_correlation.png", dpi=150)
plt.show()
```

**What to look for:** `tenure` and `Contract` will appear as strongest negative
correlators (longer/better contract → less churn). `MonthlyCharges` and
`InternetService` (Fiber) will be strongest positive correlators.

---

## 8. Pairplot — Numeric Features Coloured by Churn

**Purpose:** Visualise interactions between all numeric features simultaneously.

```python
pair_df = df_pd[numeric_cols + ["Churn"]].dropna()

g = sns.pairplot(pair_df, hue="Churn", hue_order=["No", "Yes"],
                 palette={"No": "steelblue", "Yes": "coral"},
                 plot_kws={"alpha": 0.3, "s": 15},
                 diag_kind="kde")
g.figure.suptitle("Pairplot of Numeric Features by Churn",
                   y=1.02, fontsize=14, fontweight="bold")

g.figure.savefig("docs/plots/08_pairplot.png", dpi=150)
plt.show()
```

---

## 9. Service Features Heatmap (Churn Rate Grid)

**Purpose:** See at a glance which service add-ons correlate with churn.
Useful for spotting whether customers who opt out of protection services churn more.

```python
churn_rates = {}
for col in service_cols:
    rates = (
        df_pd.groupby(col)["Churn"]
        .apply(lambda s: (s == "Yes").mean())
    )
    churn_rates[col] = rates

heat_df = pd.DataFrame(churn_rates).T   # features as rows, Yes/No as cols

fig, ax = plt.subplots(figsize=(6, 7))
sns.heatmap(heat_df, annot=True, fmt=".0%", cmap="YlOrRd",
            linewidths=0.5, vmin=0, vmax=0.6, ax=ax)
ax.set_title("Churn Rate by Service Feature & Status",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Subscribed to Service?")

plt.tight_layout()
plt.savefig("docs/plots/09_service_heatmap.png", dpi=150)
plt.show()
```

**What to look for:** Customers who do **not** subscribe to security/backup/support
services consistently churn at higher rates.

---

## 10. Monthly Charges vs Tenure — Scatter by Churn

**Purpose:** See if the high-charge + low-tenure zone is a hotspot for churn.

```python
fig, ax = plt.subplots(figsize=(9, 6))

sns.scatterplot(data=df_pd, x="tenure", y="MonthlyCharges",
                hue="Churn", hue_order=["No", "Yes"],
                palette={"No": "steelblue", "Yes": "coral"},
                alpha=0.5, s=25, ax=ax)

ax.set_title("Monthly Charges vs Tenure, coloured by Churn",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Tenure (months)")
ax.set_ylabel("Monthly Charges ($)")

plt.tight_layout()
plt.savefig("docs/plots/10_scatter_tenure_charges.png", dpi=150)
plt.show()
```

**What to look for:** A dense coral cluster in the **top-left** (high charges, low
tenure) reveals the highest-risk segment — new customers on expensive plans.

---

## Output Summary

| # | Plot | File |
|---|---|---|
| 1 | Target class distribution | `01_target_distribution.png` |
| 2 | KDE distributions by Churn | `02_numeric_kde.png` |
| 3 | Box plots by Churn | `03_numeric_boxplots.png` |
| 4 | Churn rate by categorical feature | `04_binary_churn_rates.png` / `04_nominal_churn_rates.png` |
| 5 | Churn rate by tenure bucket | `05_tenure_churn_rate.png` |
| 6 | Numeric correlation heatmap | `06_correlation_heatmap.png` |
| 7 | Point-biserial correlation vs Churn | `07_pointbiserial_correlation.png` |
| 8 | Pairplot of numeric features | `08_pairplot.png` |
| 9 | Service feature churn rate grid | `09_service_heatmap.png` |
| 10 | Scatter: tenure vs charges by Churn | `10_scatter_tenure_charges.png` |

> All plots save to `docs/plots/`. Create the directory first:
> ```python
> import os; os.makedirs("docs/plots", exist_ok=True)
> ```
