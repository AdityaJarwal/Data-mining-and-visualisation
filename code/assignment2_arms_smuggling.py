# Assignment 2 — Topic 11: Emerging Trends in cross-border narcotics and arms
# smuggling (DMV Mandatory Course Assignment, Section 13)
# Student: Aditya Jarwal, Roll No. 12413050
# Dataset: synthetic, seeded with the student's roll number (as Section 13 allows).
# Run: python3 assignment2_arms_smuggling.py
# Writes: ../data/arms_smuggling.csv and figures into ../figures/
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

SEED = 12413050
np.random.seed(SEED)
OUT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(OUT, "..", "data")
FIG = os.path.join(OUT, "..", "figures")
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# ---------- 1. Synthetic dataset: 900 seizure / consignment records (2020-2025) ----------
SECTORS = ["Western", "Northern", "Eastern", "Coastal", "Air"]
STATES = {"Western": ["Gujarat", "Rajasthan", "Punjab"],
          "Northern": ["J&K", "Uttarakhand", "Himachal Pradesh"],
          "Eastern": ["West Bengal", "Assam", "Arunachal Pradesh"],
          "Coastal": ["Maharashtra", "Kerala", "Tamil Nadu"],
          "Air": ["Delhi", "Maharashtra", "Karnataka"]}
COMMODITY = ["Narcotics", "Arms", "Dual-use"]
CONCEAL = ["Vehicle", "Drone", "Courier", "Human carrier", "Container"]
N = 900
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
base_val = {"Narcotics": 1.8, "Arms": 3.4, "Dual-use": 2.6}   # Rs crore, typical
base_qty = {"Narcotics": 42, "Arms": 9, "Dual-use": 18}       # kg / units
rows = []
for i in range(N):
    y = int(np.random.choice(YEARS, p=[0.10, 0.13, 0.16, 0.19, 0.20, 0.22]))
    sec = np.random.choice(SECTORS, p=[0.28, 0.22, 0.20, 0.16, 0.14])
    com = np.random.choice(COMMODITY, p=[0.52, 0.30, 0.18])
    con = np.random.choice(CONCEAL, p=[0.30, 0.14, 0.22, 0.18, 0.16])
    qty = max(0.5, np.random.lognormal(np.log(base_qty[com]), 0.7))
    val = max(0.05, np.random.lognormal(np.log(base_val[com]), 0.8)
              * (1 + 0.12 * (y - 2020)))                       # values rise over years
    prior = int(np.random.poisson(2.2 if sec in ("Western", "Northern") else 1.2))
    rows.append({"record_id": f"SM-{y}-{i + 1:04d}", "year": y, "border_sector": sec,
                 "state": np.random.choice(STATES[sec]), "commodity": com,
                 "concealment": con, "quantity": round(qty, 1),
                 "est_value_cr": round(val, 2), "prior_seizures_route": prior,
                 "drones_sighted": int(np.random.poisson(1.5 if con == "Drone" else 0.3))})
df = pd.DataFrame(rows)
# high-risk target: large value, large quantity, or a route with many prior seizures
df["high_risk"] = ((df.est_value_cr > df.est_value_cr.quantile(0.65))
                   | (df.quantity > df.quantity.quantile(0.70))
                   | (df.prior_seizures_route >= 4)).astype(int)
# built-in outliers: a few very large consignments
out_idx = np.random.choice(df.index, 8, replace=False)
df.loc[out_idx, "est_value_cr"] *= np.random.uniform(5, 10, 8)
out_idx2 = np.random.choice(df.index, 6, replace=False)
df.loc[out_idx2, "quantity"] *= np.random.uniform(4, 8, 6)
# built-in missing values (as in real seizure records)
for col, frac in [("est_value_cr", 0.04), ("quantity", 0.03),
                  ("prior_seizures_route", 0.03)]:
    df.loc[df.sample(frac=frac, random_state=SEED).index, col] = np.nan
df.to_csv(os.path.join(DATA, "arms_smuggling.csv"), index=False)
print(f"Dataset: {len(df)} rows, {df.shape[1]} columns | saved to data/arms_smuggling.csv")
print("Missing values before imputation:\n", df.isna().sum().to_string())

# ---------- 2. Missing-value imputation (mean / median) ----------
df["est_value_cr"] = df["est_value_cr"].fillna(df["est_value_cr"].median())
df["quantity"] = df["quantity"].fillna(df["quantity"].mean())
df["prior_seizures_route"] = df["prior_seizures_route"].fillna(
    df["prior_seizures_route"].median())
print("Missing values after imputation:", int(df.isna().sum().sum()))
print("High-risk share:", round(100 * df["high_risk"].mean(), 1), "% | "
      "commodity mix:\n", df["commodity"].value_counts().to_string())

# ---------- 3. Outlier detection: Z-score and Tukey IQR fences ----------
z = np.abs(stats.zscore(df["est_value_cr"]))
print(f"Z-score outliers (|z| > 3) in est_value_cr: {int((z > 3).sum())}")
q1, q3 = df["est_value_cr"].quantile([0.25, 0.75])
iqr = q3 - q1
print(f"Tukey IQR outliers in est_value_cr: "
      f"{int(((df['est_value_cr'] < q1 - 1.5 * iqr) | (df['est_value_cr'] > q3 + 1.5 * iqr)).sum())}")

# ---------- 4. Binning / noise smoothing (equal-width bins) ----------
df["value_bin"] = pd.cut(df["est_value_cr"], bins=4,
                         labels=["Low", "Medium", "High", "Very high"])
print("Equal-width bins of est_value_cr:\n", df["value_bin"].value_counts().to_string())

# ---------- 5. Normalisation (Min-Max) and supervised discretisation ----------
mm = MinMaxScaler()
df["value_norm"] = mm.fit_transform(df[["est_value_cr"]])
print("Min-Max normalised est_value_cr: min =", round(df["value_norm"].min(), 3),
      " max =", round(df["value_norm"].max(), 3))
kbd = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="quantile")
df["value_level"] = kbd.fit_transform(df[["est_value_cr"]]).astype(int)
print("Supervised discretisation (quantile, 3 levels 0=low,1=mid,2=high):\n",
      df["value_level"].value_counts().sort_index().to_string())

# ---------- 6. MODEL — Classifier: flag high-risk consignments (leakage-free Pipeline) ----------
X = pd.get_dummies(df[["year", "quantity", "est_value_cr", "prior_seizures_route",
                       "drones_sighted", "border_sector", "commodity",
                       "concealment"]],
                   columns=["border_sector", "commodity", "concealment"],
                   drop_first=True)
y = df["high_risk"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                 ("scaler", StandardScaler()),
                 ("clf", RandomForestClassifier(n_estimators=200, random_state=42,
                                                n_jobs=-1))])
pipe.fit(Xtr, ytr)
pred = pipe.predict(Xte)
print(f"\nCLASSIFIER (leakage-free pipeline: imputer + scaler + Random Forest):")
print(f"  test accuracy = {accuracy_score(yte, pred):.4f}, precision = "
      f"{precision_score(yte, pred, zero_division=0):.4f}, recall = "
      f"{recall_score(yte, pred, zero_division=0):.4f}, F1 = "
      f"{f1_score(yte, pred, zero_division=0):.4f}")
print("  Confusion matrix (rows=true, cols=pred; 0=low risk, 1=high risk):\n",
      confusion_matrix(yte, pred))
cv = cross_val_score(Pipeline([("imputer", SimpleImputer(strategy="median")),
                               ("scaler", StandardScaler()),
                               ("clf", RandomForestClassifier(
                                   n_estimators=200, random_state=42, n_jobs=-1))]),
                     X, y, cv=5, scoring="accuracy")
print(f"  5-fold cross-validated accuracy: mean = {cv.mean():.4f}, std = {cv.std():.4f}")
rf = pipe.named_steps["clf"]
print("  Top features (importance):")
for f, v in sorted(zip(X.columns, rf.feature_importances_),
                   key=lambda t: -t[1])[:6]:
    print(f"    {f}: {v:.3f}")

# ---------- 7. PCA: dimensionality reduction ----------
num = df[["quantity", "est_value_cr", "prior_seizures_route", "drones_sighted", "year"]]
pca = PCA().fit(StandardScaler().fit_transform(num))
print("\nPCA explained variance ratio:", np.round(pca.explained_variance_ratio_, 3))
print("Cumulative variance, first 2 PCs:",
      round(float(pca.explained_variance_ratio_[:2].sum()), 3))

# ---------- 8. k-Means clustering of corridors (k = 3) ----------
km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(
    StandardScaler().fit_transform(num))
df["cluster"] = km.labels_
print("k-Means cluster sizes:", np.bincount(km.labels_))
print("Cluster profiles (mean value Rs cr, quantity, prior seizures, high-risk %):\n",
      df.groupby("cluster").agg(value=("est_value_cr", "mean"),
                                quantity=("quantity", "mean"),
                                prior=("prior_seizures_route", "mean"),
                                high_risk_pct=("high_risk",
                                              lambda s: round(100 * s.mean(), 1)))
      .round(2).to_string())

# ---------- 9. OLAP roll-up (year) and drill-down (2025 by sector) ----------
roll = df.groupby("year").agg(records=("record_id", "count"),
                              total_value_cr=("est_value_cr", "sum"),
                              high_risk_cases=("high_risk", "sum"),
                              mean_value_cr=("est_value_cr", "mean"))
print("\nOLAP roll-up by year:\n", roll.round(2).to_string())
print("\nDrill-down, 2025 by border sector (records, total value Rs cr):\n",
      df[df.year == 2025].groupby("border_sector").agg(
          records=("record_id", "count"),
          total_value_cr=("est_value_cr", "sum")).round(2).to_string())
print("\nTotal estimated value 2020-2025: Rs",
      f"{df['est_value_cr'].sum():.1f} crore | arms share of records:",
      f"{100 * (df['commodity'] == 'Arms').mean():.1f}%")
print("Records 2020 vs 2025:",
      f"{int((df.year == 2020).sum())} -> {int((df.year == 2025).sum())}")

# ---------- 10. One-way ANOVA: does mean value differ by border sector? ----------
groups = [df[df.border_sector == s]["est_value_cr"] for s in SECTORS]
F, p = stats.f_oneway(*groups)
print(f"\nANOVA H0: mean estimated value is equal across the 5 border sectors. "
      f"F = {F:.2f}, p = {p:.4g} -> "
      + ("reject H0: mean value differs by sector."
         if p < 0.05 else "fail to reject H0."))
print("Mean value by sector (Rs crore):\n",
      df.groupby("border_sector")["est_value_cr"].mean().round(2).to_string())

# ---------- 11. Extra Section 3 techniques (demonstration steps) ----------
# These steps demonstrate the remaining techniques from Section 3 of the
# manual. They work on copies of the data, so they do not change the dataset,
# the model or any number reported above. The main pipeline keeps its
# mean/median imputation (section 2).
# (a) k-NN imputation and regression imputation, on a copy with fresh gaps
demo = df[["est_value_cr", "quantity", "prior_seizures_route"]].copy()
for col in demo.columns:
    demo.loc[demo.sample(frac=0.05, random_state=7).index, col] = np.nan
n_miss = int(demo.isna().sum().sum())
knn_imp = KNNImputer(n_neighbors=5).fit_transform(demo)
reg_imp = IterativeImputer(random_state=0, max_iter=10).fit_transform(demo)
print(f"\nk-NN + REGRESSION IMPUTATION (demo on a copy, 5% fresh gaps): "
      f"{n_miss} missing values")
print("  k-NN (k=5) value mean, with gaps vs imputed: "
      f"{demo['est_value_cr'].mean():.2f} -> {knn_imp[:, 0].mean():.2f}")
print("  Regression (IterativeImputer) value mean, with gaps vs imputed: "
      f"{demo['est_value_cr'].mean():.2f} -> {reg_imp[:, 0].mean():.2f}")
print("  Missing values left after k-NN:", int(np.isnan(knn_imp).sum()),
      "| after regression:", int(np.isnan(reg_imp).sum()))
# (b) Chi-square test of independence (redundancy test): sector vs commodity
ct = pd.crosstab(df["border_sector"], df["commodity"])
chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
print("\nCHI-SQUARE test of independence (border_sector x commodity):")
print(ct.to_string())
print(f"  chi2 = {chi2:.2f}, dof = {dof}, p = {p_chi:.4g} -> "
      + ("reject independence: the two fields carry overlapping information."
         if p_chi < 0.05 else "fail to reject independence."))
# (c) OLAP Slice, Dice and Pivot (roll-up and drill-down are in section 9)
sl = df[(df.year == 2025) & (df.border_sector == "Western")][
    "est_value_cr"].sum()
print(f"\nOLAP SLICE (year=2025, sector=Western): total value = "
      f"Rs {sl:.2f} crore")
dice = (df[df.year.isin([2023, 2024, 2025])
         & df.border_sector.isin(["Western", "Northern"])]
        .groupby("year")["record_id"].count())
print("OLAP DICE (years 2023-2025, sectors Western/Northern) — records by "
      "year:\n", dice.to_string())
piv = df.pivot_table(index="year", columns="border_sector",
                     values="est_value_cr", aggfunc="sum")
print("OLAP PIVOT (total value Rs crore, rows=year, columns=sector):\n",
      piv.round(2).to_string())
# (d) Semi-structured (JSON) data exploration
sample = df.head(5)[["record_id", "year", "border_sector", "commodity",
                     "est_value_cr"]].to_dict(orient="records")
json_path = os.path.join(DATA, "arms_smuggling_sample.json")
with open(json_path, "w") as f:
    json.dump(sample, f, indent=2)
with open(json_path) as f:
    back = json.load(f)
print(f"\nJSON sample: {len(back)} records written to "
      f"data/arms_smuggling_sample.json and read back; keys per record: "
      f"{sorted(back[0].keys())}")
# (e) Multi-source schema integration + entity/conflict resolution: a sector
# registry (second source) is merged on border_sector. The Western sector is
# deliberately entered twice with a conflicting nodal agency; the duplicate
# is dropped (keep first) before the merge.
registry = pd.DataFrame({
    "border_sector": SECTORS,
    "nodal_agency": ["BSF Western Command", "BSF Northern Command",
                     "BSF Eastern Command", "Indian Coast Guard",
                     "CISF Airport Sector"],
    "hq_state": ["Gujarat", "J&K", "West Bengal", "Maharashtra", "Delhi"],
})
registry = pd.concat([registry, pd.DataFrame(
    {"border_sector": ["Western"], "nodal_agency": ["BSF Gujarat Frontier"],
     "hq_state": ["Rajasthan"]})], ignore_index=True)
n_before = len(registry)
registry = registry.drop_duplicates(subset="border_sector", keep="first")
merged = df.merge(registry, on="border_sector", how="left")
print(f"\nSCHEMA INTEGRATION: sector registry had {n_before} rows (Western "
      f"entered twice, with a conflicting nodal agency); after dropping the "
      f"duplicate: {len(registry)} rows")
print(f"  Merged dataset shape: {merged.shape} (was {df.shape}); rows lost: "
      f"{len(df) - len(merged)}; agency matched for all records: "
      f"{bool(merged['nodal_agency'].notna().all())}")

# ---------- 12. Charts ----------
plt.figure(figsize=(7, 5.5))
sns.heatmap(df[["quantity", "est_value_cr", "prior_seizures_route",
                "drones_sighted", "year"]].corr(),
            annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap — Cross-Border Smuggling Records")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "a2_heatmap.png"), dpi=200); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
ax[0].hist(df["est_value_cr"], bins=20, color="#1f4e79", edgecolor="black")
ax[0].set_title("Histogram — Value (Rs crore)"); ax[0].set_xlabel("Rs crore")
s = np.sort(df["est_value_cr"]); ax[1].plot(s, np.arange(1, len(s) + 1) / len(s),
                                            color="#2e75b6")
ax[1].set_title("ECDF — Value (Rs crore)"); ax[1].set_xlabel("Rs crore")
sns.violinplot(data=df, x="border_sector", y="est_value_cr", ax=ax[2])
ax[2].set_title("Violin — Value by Sector"); ax[2].tick_params(axis="x", rotation=20)
sns.boxplot(data=df, x="border_sector", y="est_value_cr", ax=ax[3])
ax[3].set_title("Box Plot — Value by Sector"); ax[3].tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "a2_distributions.png"), dpi=200); plt.close()

cm = confusion_matrix(yte, pred)
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Low risk", "High risk"], yticklabels=["Low risk", "High risk"])
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title("Confusion Matrix — High-Risk Classifier (test set)")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "a2_confusion.png"), dpi=200); plt.close()

# Executive dashboard (2 x 2)
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
roll["records"].plot(kind="bar", ax=ax[0, 0], color="#1f4e79")
ax[0, 0].set_title("Records by Year"); ax[0, 0].set_ylabel("Records")
df.groupby("border_sector")["est_value_cr"].sum().plot(kind="bar", ax=ax[0, 1],
                                                       color="#2e75b6")
ax[0, 1].set_title("Total Value by Border Sector (Rs crore)")
ax[0, 1].tick_params(axis="x", rotation=20)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax[1, 0],
            xticklabels=["Low", "High"], yticklabels=["Low", "High"])
ax[1, 0].set_title("Confusion Matrix — High-Risk Classifier")
ax[1, 0].set_xlabel("Predicted"); ax[1, 0].set_ylabel("Actual")
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
imp.tail(5).plot(kind="barh", ax=ax[1, 1], color="#548235")
ax[1, 1].set_title("Top 5 Features — High-Risk Classifier")
fig.suptitle("Executive Dashboard — Cross-Border Narcotics and Arms Smuggling",
             fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(FIG, "a2_dashboard.png"), dpi=200); plt.close()
print("\nFigures saved: a2_heatmap.png, a2_distributions.png, a2_confusion.png, "
      "a2_dashboard.png")
print("DONE — Assignment 2 complete.")
