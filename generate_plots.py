import os
import polars as pl
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving files
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pointbiserialr

os.makedirs("plots", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

# ── Load & clean ──────────────────────────────────────────────────────────────
df = pl.read_csv("data/telco-customer-churn.csv", null_values=[""])

service_cols = [
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
df = df.with_columns([
    pl.col(c).replace({"No phone service": "No", "No internet service": "No"})
    for c in service_cols
])

df_pd = df.to_pandas()

numeric_cols  = ["tenure", "MonthlyCharges", "TotalCharges"]
binary_cols   = ["gender", "Partner", "Dependents", "PhoneService",
                 "PaperlessBilling"] + service_cols
nominal_cols  = ["InternetService", "Contract", "PaymentMethod"]

print("Data loaded. Generating plots...")

# ── 1. Target distribution ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

sns.countplot(data=df_pd, x="Churn", order=["No", "Yes"],
              hue="Churn", hue_order=["No", "Yes"],
              palette={"No": "steelblue", "Yes": "coral"},
              legend=False, ax=axes[0])
axes[0].set_title("Churn Count")
for bar in axes[0].patches:
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 30,
                 f"{int(bar.get_height()):,}", ha="center", fontsize=11)

counts = df_pd["Churn"].value_counts()
axes[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
            colors=["steelblue", "coral"], startangle=90)
axes[1].set_title("Churn Proportion")

plt.suptitle("Target Distribution", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/01_target_distribution.png", dpi=150)
plt.close()
print("  01 done")

# ── 2. KDE distributions by Churn ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, col in zip(axes, numeric_cols):
    sns.kdeplot(data=df_pd.dropna(subset=[col]), x=col, hue="Churn",
                hue_order=["No", "Yes"],
                palette={"No": "steelblue", "Yes": "coral"},
                fill=True, alpha=0.4, ax=ax)
    ax.set_title(f"Distribution of {col}")

plt.suptitle("Numeric Features — KDE by Churn", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/02_numeric_kde.png", dpi=150)
plt.close()
print("  02 done")

# ── 3. Box plots ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, col in zip(axes, numeric_cols):
    sns.boxplot(data=df_pd, x="Churn", y=col, order=["No", "Yes"],
                hue="Churn", hue_order=["No", "Yes"],
                palette={"No": "steelblue", "Yes": "coral"},
                width=0.5, legend=False, ax=ax)
    ax.set_title(f"{col} by Churn")

plt.suptitle("Numeric Features — Box Plots by Churn", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/03_numeric_boxplots.png", dpi=150)
plt.close()
print("  03 done")

# ── 4a. Churn rate — binary features ─────────────────────────────────────────
def churn_rate_plot(ax, col):
    rates = (
        df_pd.groupby(col)["Churn"]
        .apply(lambda s: (s == "Yes").mean())
        .reset_index()
        .rename(columns={"Churn": "churn_rate"})
        .sort_values("churn_rate", ascending=False)
    )
    sns.barplot(data=rates, x=col, y="churn_rate", ax=ax,
                palette="rocket_r", order=rates[col], hue=rates[col],
                legend=False)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Churn Rate")
    ax.set_xlabel("")
    ax.set_title(col)
    ax.tick_params(axis="x", rotation=30)
    for bar in ax.patches:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    h + 0.01, f"{h:.0%}", ha="center", fontsize=9)

n_binary = len(binary_cols)
n_cols = 4
n_rows = int(np.ceil(n_binary / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 4))
axes = axes.flatten()
for ax, col in zip(axes, binary_cols):
    churn_rate_plot(ax, col)
for ax in axes[n_binary:]:
    ax.set_visible(False)

plt.suptitle("Churn Rate by Binary Feature", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/04a_binary_churn_rates.png", dpi=150)
plt.close()
print("  04a done")

# ── 4b. Churn rate — nominal features ────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col in zip(axes, nominal_cols):
    churn_rate_plot(ax, col)

plt.suptitle("Churn Rate by Nominal Feature", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/04b_nominal_churn_rates.png", dpi=150)
plt.close()
print("  04b done")

# ── 5. Tenure buckets ─────────────────────────────────────────────────────────
df_pd["tenure_bin"] = pd.cut(df_pd["tenure"],
                              bins=[0, 6, 12, 24, 36, 48, 72],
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
            palette="flare_r", ax=ax, hue="tenure_bin", legend=False)
ax.set_ylim(0, 0.7)
ax.set_xlabel("Tenure Bucket")
ax.set_ylabel("Churn Rate")
ax.set_title("Churn Rate by Tenure Bucket", fontsize=13, fontweight="bold")
for bar in ax.patches:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.0%}", ha="center")

plt.tight_layout()
plt.savefig("plots/05_tenure_churn_rate.png", dpi=150)
plt.close()
print("  05 done")

# ── 6. Numeric correlation heatmap ────────────────────────────────────────────
corr_df = df_pd[numeric_cols].copy()
corr_df["Churn"] = (df_pd["Churn"] == "Yes").astype(int)
corr_matrix = corr_df.corr()

fig, ax = plt.subplots(figsize=(7, 5))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, mask=mask, linewidths=0.5,
            vmin=-1, vmax=1, ax=ax)
ax.set_title("Numeric Feature Correlation (with Churn)", fontsize=13, fontweight="bold")

plt.tight_layout()
plt.savefig("plots/06_correlation_heatmap.png", dpi=150)
plt.close()
print("  06 done")

# ── 7. Point-biserial correlation ─────────────────────────────────────────────
encode_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
df_enc = df_pd.copy()
df_enc["Churn_bin"] = (df_enc["Churn"] == "Yes").astype(int)

for col in binary_cols + ["SeniorCitizen"]:
    if df_enc[col].dtype == object:
        df_enc[col] = df_enc[col].map(encode_map).fillna(0)

for col in nominal_cols:
    df_enc[col] = df_enc[col].astype("category").cat.codes

feature_cols = numeric_cols + binary_cols + ["SeniorCitizen"] + nominal_cols

pb_corrs = {}
for col in feature_cols:
    valid = df_enc[[col, "Churn_bin"]].dropna()
    try:
        r, _ = pointbiserialr(valid["Churn_bin"], valid[col].astype(float))
        pb_corrs[col] = r
    except Exception:
        pass   # skip any column that can't be cast to float

pb_df = (pd.Series(pb_corrs)
           .rename("correlation")
           .reset_index()
           .rename(columns={"index": "feature"})
           .sort_values("correlation"))

colors = ["coral" if x > 0 else "steelblue" for x in pb_df["correlation"]]

fig, ax = plt.subplots(figsize=(9, 10))
sns.barplot(data=pb_df, x="correlation", y="feature",
            palette=colors, ax=ax, hue="feature", legend=False)
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_title("Point-Biserial Correlation with Churn\n(red = positive, blue = negative)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Correlation Coefficient")

plt.tight_layout()
plt.savefig("plots/07_pointbiserial_correlation.png", dpi=150)
plt.close()
print("  07 done")

# ── 8. Pairplot ───────────────────────────────────────────────────────────────
pair_df = df_pd[numeric_cols + ["Churn"]].dropna()

g = sns.pairplot(pair_df, hue="Churn", hue_order=["No", "Yes"],
                 palette={"No": "steelblue", "Yes": "coral"},
                 plot_kws={"alpha": 0.3, "s": 15},
                 diag_kind="kde")
g.figure.suptitle("Pairplot of Numeric Features by Churn",
                   y=1.02, fontsize=14, fontweight="bold")

g.figure.savefig("plots/08_pairplot.png", dpi=150, bbox_inches="tight")
plt.close()
print("  08 done")

# ── 9. Service feature churn rate heatmap ─────────────────────────────────────
churn_rates = {}
for col in service_cols:
    churn_rates[col] = (
        df_pd.groupby(col)["Churn"]
        .apply(lambda s: (s == "Yes").mean())
    )

heat_df = pd.DataFrame(churn_rates).T

fig, ax = plt.subplots(figsize=(6, 7))
sns.heatmap(heat_df, annot=True, fmt=".0%", cmap="YlOrRd",
            linewidths=0.5, vmin=0, vmax=0.6, ax=ax)
ax.set_title("Churn Rate by Service Feature & Status",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Subscribed to Service?")

plt.tight_layout()
plt.savefig("plots/09_service_heatmap.png", dpi=150)
plt.close()
print("  09 done")

# ── 10. Scatter: tenure vs MonthlyCharges ────────────────────────────────────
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
plt.savefig("plots/10_scatter_tenure_charges.png", dpi=150)
plt.close()
print("  10 done")

print("\nAll plots saved to plots/")
