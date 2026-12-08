# Assignment 1 — Topic 46: Manufacturing Linked Incentive (MLI) scheme for the
# domestic production of firearms (DMV Mandatory Course Assignment, Section 13)
# Student: Aditya Jarwal, Roll No. 12413050
# Dataset: synthetic, seeded with the student's roll number (as Section 13 allows).
# Run: python3 assignment1_mli_firearms.py
# Writes: ../data/mli_firearms.csv and figures into ../figures/
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, KBinsDiscretizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, r2_score,
                             mean_squared_error)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

SEED = 12413050
np.random.seed(SEED)
OUT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(OUT, "..", "data")
FIG = os.path.join(OUT, "..", "figures")
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# ---------- 1. Synthetic dataset: 120 firms x 6 years (2020-2025) = 720 rows ----------
STATES = ["Uttar Pradesh", "Madhya Pradesh", "Maharashtra", "Tamil Nadu",
          "Telangana", "Punjab", "Uttarakhand", "Rajasthan"]
TYPES = ["Public", "Private", "MSME"]
N_FIRMS = 120
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
base_cap = {"Public": 9000, "Private": 6500, "MSME": 1400}
rows = []
for f in range(N_FIRMS):
    ftype = np.random.choice(TYPES, p=[0.2, 0.45, 0.35])
    state = np.random.choice(STATES)
    cap0 = base_cap[ftype] * np.random.uniform(0.6, 1.4)
    for y in YEARS:
        incentive = max(0.0, np.random.normal(14 if ftype != "MSME" else 4.5, 5)
                        * (1 + 0.22 * (y - 2020)))          # Rs crore, rises with MLI
        invest = max(2.0, np.random.normal(38 if ftype != "MSME" else 9, 12))
        rnd = max(0.2, np.random.normal(6.0 if ftype != "MSME" else 1.2, 2.0))
        work = int(cap0 / 18 * np.random.uniform(0.8, 1.2))
        cap = cap0 * (1 + 0.10 * (y - 2020))                # capacity grows yearly
        # output grows with incentive, investment, capacity and R&D (plus noise)
        output = (cap * 0.72 + incentive * 260 + invest * 55 + rnd * 320
                  + np.random.normal(0, 700))
        output = max(100, output)
        defect = max(0.2, np.random.normal(3.4 - 0.05 * rnd - 0.01 * incentive, 1.1))
        comply = float(np.clip(np.random.normal(84 - 1.8 * defect
                                                + 0.15 * rnd, 6), 40, 99))
        rows.append({"firm_id": f"F{f + 1:03d}", "year": y, "firm_type": ftype,
                     "state": state, "incentive_cr": round(incentive, 2),
                     "investment_cr": round(invest, 2), "capacity_units": int(cap),
                     "workforce": work, "rnd_cr": round(rnd, 2),
                     "output_units": int(output), "defect_rate_pct": round(defect, 2),
                     "compliance_score": round(comply, 1)})
df = pd.DataFrame(rows)
# quality-risk class from defect rate and compliance (the classifier target)
df["quality_risk"] = np.where((df.defect_rate_pct > 4.5)
                              | (df.compliance_score < 70), "High",
                              np.where((df.defect_rate_pct > 3.0)
                                       | (df.compliance_score < 82), "Medium", "Low"))
# built-in outliers: a few very large incentive / output rows
out_idx = np.random.choice(df.index, 6, replace=False)
df.loc[out_idx, "incentive_cr"] *= np.random.uniform(4, 7, 6)
out_idx2 = np.random.choice(df.index, 6, replace=False)
df.loc[out_idx2, "output_units"] = (df.loc[out_idx2, "output_units"] * 2.5).astype(int)
# built-in missing values (as in real returns data)
for col, frac in [("incentive_cr", 0.04), ("rnd_cr", 0.05), ("defect_rate_pct", 0.03)]:
    df.loc[df.sample(frac=frac, random_state=SEED).index, col] = np.nan
df.to_csv(os.path.join(DATA, "mli_firearms.csv"), index=False)
print(f"Dataset: {len(df)} rows, {df.shape[1]} columns | saved to data/mli_firearms.csv")
print("Missing values before imputation:\n", df.isna().sum().to_string())

# ---------- 2. Missing-value imputation (mean / median) ----------
df["incentive_cr"] = df["incentive_cr"].fillna(df["incentive_cr"].median())
df["rnd_cr"] = df["rnd_cr"].fillna(df["rnd_cr"].mean())
df["defect_rate_pct"] = df["defect_rate_pct"].fillna(df["defect_rate_pct"].median())
print("Missing values after imputation:", int(df.isna().sum().sum()))

# ---------- 3. Outlier detection: Z-score and Tukey IQR fences ----------
z = np.abs(stats.zscore(df["output_units"]))
print(f"Z-score outliers (|z| > 3) in output_units: {int((z > 3).sum())}")
q1, q3 = df["output_units"].quantile([0.25, 0.75])
iqr = q3 - q1
print(f"Tukey IQR outliers in output_units: "
      f"{int(((df['output_units'] < q1 - 1.5 * iqr) | (df['output_units'] > q3 + 1.5 * iqr)).sum())}")

# ---------- 4. Binning / noise smoothing (equal-width bins) ----------
df["output_bin"] = pd.cut(df["output_units"], bins=4,
                          labels=["Low", "Medium", "High", "Very high"])
print("Equal-width bins of output_units:\n", df["output_bin"].value_counts().to_string())

# ---------- 5. Normalisation (Min-Max) and supervised discretisation ----------
mm = MinMaxScaler()
df["incentive_norm"] = mm.fit_transform(df[["incentive_cr"]])
print("Min-Max normalised incentive: min =", round(df["incentive_norm"].min(), 3),
      " max =", round(df["incentive_norm"].max(), 3))
kbd = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="quantile")
df["output_level"] = kbd.fit_transform(df[["output_units"]]).astype(int)
print("Supervised discretisation (quantile, 3 levels 0=low,1=mid,2=high):\n",
      df["output_level"].value_counts().sort_index().to_string())

# ---------- 6. MODEL 1 — Regression: forecast annual output (Random Forest) ----------
FEATS = ["incentive_cr", "investment_cr", "capacity_units", "workforce",
         "rnd_cr", "year"]
X = pd.get_dummies(df[FEATS + ["firm_type"]], columns=["firm_type"], drop_first=True)
y_reg = df["output_units"]
Xtr_r, Xte_r, ytr_r, yte_r = train_test_split(X, y_reg, test_size=0.3, random_state=42)
rf_reg = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf_reg.fit(Xtr_r, ytr_r)
pred_reg = rf_reg.predict(Xte_r)
print(f"\nREGRESSION (Random Forest, forecast output_units): test R2 = "
      f"{r2_score(yte_r, pred_reg):.4f}, RMSE = "
      f"{mean_squared_error(yte_r, pred_reg) ** 0.5:.1f} units")
cv = cross_val_score(RandomForestRegressor(n_estimators=200, random_state=42,
                                           n_jobs=-1), X, y_reg, cv=5,
                     scoring="r2")
print(f"5-fold cross-validated R2: mean = {cv.mean():.4f}, std = {cv.std():.4f}")
print("Top regression features:")
for f, v in sorted(zip(X.columns, rf_reg.feature_importances_),
                   key=lambda t: -t[1])[:5]:
    print(f"  {f}: {v:.3f}")

# ---------- 7. MODEL 2 — Classifier: predict output class (leakage-free Pipeline) ----------
# Target is the quantile-binned output level (Low / Mid / High). output_units
# itself is NOT a feature, so there is no leakage; quality_risk (defined from
# defect rate and compliance) is kept only as a descriptive column, not a target.
df["output_class"] = pd.Series(["Low", "Mid", "High"])[df["output_level"]].values
y_clf = df["output_class"]
Xc = pd.get_dummies(df[FEATS + ["firm_type"]],
                    columns=["firm_type"], drop_first=True)
Xtr, Xte, ytr, yte = train_test_split(Xc, y_clf, test_size=0.3, random_state=42,
                                      stratify=y_clf)
pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                 ("scaler", StandardScaler()),
                 ("clf", RandomForestClassifier(n_estimators=200, random_state=42,
                                                n_jobs=-1))])
pipe.fit(Xtr, ytr)
pred = pipe.predict(Xte)
LABELS = ["High", "Low", "Mid"]
print(f"\nCLASSIFIER (leakage-free pipeline: imputer + scaler + Random Forest):")
print(f"  test accuracy = {accuracy_score(yte, pred):.4f}, precision (macro) = "
      f"{precision_score(yte, pred, average='macro', zero_division=0):.4f}, "
      f"recall (macro) = {recall_score(yte, pred, average='macro', zero_division=0):.4f}, "
      f"F1 (macro) = {f1_score(yte, pred, average='macro', zero_division=0):.4f}")
print("  Confusion matrix (rows=true, cols=pred; High, Low, Mid):\n",
      confusion_matrix(yte, pred, labels=LABELS))
rf_clf = pipe.named_steps["clf"]
print("  Top classifier features:")
for f, v in sorted(zip(Xc.columns, rf_clf.feature_importances_),
                   key=lambda t: -t[1])[:5]:
    print(f"    {f}: {v:.3f}")

# ---------- 8. PCA: dimensionality reduction ----------
num = df[["incentive_cr", "investment_cr", "capacity_units", "workforce",
          "rnd_cr", "output_units", "defect_rate_pct", "compliance_score"]]
pca = PCA().fit(StandardScaler().fit_transform(num))
print("\nPCA explained variance ratio:", np.round(pca.explained_variance_ratio_, 3))
print("Cumulative variance, first 2 PCs:",
      round(float(pca.explained_variance_ratio_[:2].sum()), 3))

# ---------- 9. k-Means clustering of firms (k = 3) ----------
km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(
    StandardScaler().fit_transform(num))
df["cluster"] = km.labels_
print("k-Means cluster sizes:", np.bincount(km.labels_))
print("Cluster profiles (mean incentive, output, defect rate):\n",
      df.groupby("cluster")[["incentive_cr", "output_units",
                             "defect_rate_pct"]].mean().round(1).to_string())

# ---------- 10. OLAP roll-up (year) and drill-down (2025 by firm type) ----------
roll = df.groupby("year").agg(firms=("firm_id", "nunique"),
                              total_output=("output_units", "sum"),
                              total_incentive_cr=("incentive_cr", "sum"),
                              mean_defect_pct=("defect_rate_pct", "mean"))
print("\nOLAP roll-up by year:\n", roll.round(1).to_string())
print("\nDrill-down, 2025 by firm type (output, incentive Rs cr):\n",
      df[df.year == 2025].groupby("firm_type").agg(
          output=("output_units", "sum"),
          incentive_cr=("incentive_cr", "sum")).round(1).to_string())
print("\nTotal output 2020-2025:", f"{int(df['output_units'].sum()):,} units | "
      "total incentive: Rs", f"{df['incentive_cr'].sum():.1f} crore")
print("Output 2020 vs 2025:",
      f"{int(df[df.year == 2020]['output_units'].sum()):,} -> "
      f"{int(df[df.year == 2025]['output_units'].sum()):,} units")

# ---------- 11. One-way ANOVA: does mean output differ by firm type? ----------
groups = [df[df.firm_type == t]["output_units"] for t in TYPES]
F, p = stats.f_oneway(*groups)
print(f"\nANOVA H0: mean output is equal across Public / Private / MSME. "
      f"F = {F:.2f}, p = {p:.4g} -> "
      + ("reject H0: mean output differs by firm type."
         if p < 0.05 else "fail to reject H0."))
print("Mean output by firm type (units):\n",
      df.groupby("firm_type")["output_units"].mean().round(0).to_string())

# ---------- 12. Extra Section 3 techniques (demonstration steps) ----------
# These steps demonstrate the remaining techniques from Section 3 of the
# manual. They work on copies of the data, so they do not change the dataset,
# the models or any number reported above. The main pipeline keeps its
# mean/median imputation (section 2).
# (a) k-NN imputation and regression imputation, on a copy with fresh gaps
demo = df[["incentive_cr", "rnd_cr", "defect_rate_pct"]].copy()
for col in demo.columns:
    demo.loc[demo.sample(frac=0.05, random_state=7).index, col] = np.nan
n_miss = int(demo.isna().sum().sum())
knn_imp = KNNImputer(n_neighbors=5).fit_transform(demo)
reg_imp = IterativeImputer(random_state=0, max_iter=10).fit_transform(demo)
print(f"\nk-NN + REGRESSION IMPUTATION (demo on a copy, 5% fresh gaps): "
      f"{n_miss} missing values")
print("  k-NN (k=5) incentive mean, with gaps vs imputed: "
      f"{demo['incentive_cr'].mean():.2f} -> {knn_imp[:, 0].mean():.2f}")
print("  Regression (IterativeImputer) incentive mean, with gaps vs imputed: "
      f"{demo['incentive_cr'].mean():.2f} -> {reg_imp[:, 0].mean():.2f}")
print("  Missing values left after k-NN:", int(np.isnan(knn_imp).sum()),
      "| after regression:", int(np.isnan(reg_imp).sum()))
# (b) Chi-square test of independence (redundancy test): firm_type vs output class
ct = pd.crosstab(df["firm_type"], df["output_class"])
chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
print("\nCHI-SQUARE test of independence (firm_type x output_class):")
print(ct.to_string())
print(f"  chi2 = {chi2:.2f}, dof = {dof}, p = {p_chi:.4g} -> "
      + ("reject independence: the two fields carry overlapping information."
         if p_chi < 0.05 else "fail to reject independence."))
# (c) OLAP Slice, Dice and Pivot (roll-up and drill-down are in section 10)
sl = df[(df.year == 2025) & (df.firm_type == "Private")]["output_units"].sum()
print(f"\nOLAP SLICE (year=2025, firm_type=Private): total output = "
      f"{int(sl):,} units")
dice = (df[df.year.isin([2023, 2024, 2025])
         & df.firm_type.isin(["Private", "Public"])]
        .groupby("year")["output_units"].sum())
print("OLAP DICE (years 2023-2025, firm types Private/Public) — total output "
      "by year:\n", dice.to_string())
piv = df.pivot_table(index="year", columns="firm_type",
                     values="output_units", aggfunc="sum")
print("OLAP PIVOT (total output, rows=year, columns=firm_type):\n",
      piv.round(0).to_string())
# (d) Semi-structured (JSON) data exploration
sample = df.head(5)[["firm_id", "year", "firm_type", "state",
                     "incentive_cr", "output_units"]].to_dict(orient="records")
json_path = os.path.join(DATA, "mli_firearms_sample.json")
with open(json_path, "w") as f:
    json.dump(sample, f, indent=2)
with open(json_path) as f:
    back = json.load(f)
print(f"\nJSON sample: {len(back)} records written to "
      f"data/mli_firearms_sample.json and read back; keys per record: "
      f"{sorted(back[0].keys())}")
# (e) Multi-source schema integration + entity/conflict resolution: a firm
# registry (second source) is merged on firm_id. One firm is deliberately
# entered twice with a conflicting licence number and state; the duplicate
# is dropped (keep first) before the merge.
registry = pd.DataFrame({
    "firm_id": [f"F{i + 1:03d}" for i in range(N_FIRMS)],
    "licence_no": [f"MLI/LIC/{2020 + (i % 6)}/{i + 1:04d}"
                   for i in range(N_FIRMS)],
    "registered_state": [df[df.firm_id == f"F{i + 1:03d}"]["state"].iloc[0]
                         for i in range(N_FIRMS)],
})
registry = pd.concat([registry, pd.DataFrame(
    {"firm_id": ["F001"], "licence_no": ["MLI/LIC/2020/9999"],
     "registered_state": ["Uttar Pradesh"]})], ignore_index=True)
n_before = len(registry)
registry = registry.drop_duplicates(subset="firm_id", keep="first")
merged = df.merge(registry, on="firm_id", how="left")
print(f"\nSCHEMA INTEGRATION: firm registry had {n_before} rows (firm F001 "
      f"entered twice, with a conflicting licence/state); after dropping the "
      f"duplicate: {len(registry)} rows")
print(f"  Merged dataset shape: {merged.shape} (was {df.shape}); rows lost: "
      f"{len(df) - len(merged)}; licence matched for all firms: "
      f"{bool(merged['licence_no'].notna().all())}")

# ---------- 13. Charts ----------
plt.figure(figsize=(7, 5.5))
sns.heatmap(df[["incentive_cr", "investment_cr", "capacity_units", "workforce",
                "rnd_cr", "output_units", "defect_rate_pct",
                "compliance_score"]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap — MLI Firearms Manufacturing")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "a1_heatmap.png"), dpi=200); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
ax[0].hist(df["output_units"], bins=20, color="#1f4e79", edgecolor="black")
ax[0].set_title("Histogram — Output (units)"); ax[0].set_xlabel("Units")
s = np.sort(df["output_units"]); ax[1].plot(s, np.arange(1, len(s) + 1) / len(s),
                                            color="#2e75b6")
ax[1].set_title("ECDF — Output (units)"); ax[1].set_xlabel("Units")
sns.violinplot(data=df, x="firm_type", y="output_units", ax=ax[2])
ax[2].set_title("Violin — Output by Firm Type")
sns.boxplot(data=df, x="firm_type", y="output_units", ax=ax[3])
ax[3].set_title("Box Plot — Output by Firm Type")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "a1_distributions.png"), dpi=200); plt.close()

plt.figure(figsize=(7, 5))
plt.scatter(yte_r, pred_reg, alpha=0.5, s=18, color="#1f4e79")
lims = [min(yte_r.min(), pred_reg.min()), max(yte_r.max(), pred_reg.max())]
plt.plot(lims, lims, "r--", label="Perfect forecast")
plt.xlabel("Actual output (units)"); plt.ylabel("Predicted output (units)")
plt.title("Regression — Actual vs Predicted Output (test set)")
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIG, "a1_actual_vs_pred.png"), dpi=200); plt.close()

# Executive dashboard (2 x 2)
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
roll["total_output"].div(1000).plot(kind="bar", ax=ax[0, 0], color="#1f4e79")
ax[0, 0].set_title("Total Output by Year (thousand units)"); ax[0, 0].set_ylabel("000 units")
df.groupby("firm_type")["output_units"].mean().plot(kind="bar", ax=ax[0, 1],
                                                    color="#2e75b6")
ax[0, 1].set_title("Mean Output by Firm Type"); ax[0, 1].set_ylabel("Units")
ax[1, 0].scatter(yte_r, pred_reg, alpha=0.5, s=14, color="#1f4e79")
ax[1, 0].plot(lims, lims, "r--"); ax[1, 0].set_title("Actual vs Predicted Output")
ax[1, 0].set_xlabel("Actual"); ax[1, 0].set_ylabel("Predicted")
imp = pd.Series(rf_reg.feature_importances_, index=X.columns).sort_values()
imp.tail(5).plot(kind="barh", ax=ax[1, 1], color="#548235")
ax[1, 1].set_title("Top 5 Regression Features")
fig.suptitle("Executive Dashboard — MLI Scheme for Domestic Firearms Manufacturing",
             fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(FIG, "a1_dashboard.png"), dpi=200); plt.close()
print("\nFigures saved: a1_heatmap.png, a1_distributions.png, a1_actual_vs_pred.png, "
      "a1_dashboard.png")
print("DONE — Assignment 1 complete.")
