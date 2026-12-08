# Data Mining and Visualization — Mandatory Course Assignments

**Student:** Aditya Jarwal (Roll No. 12413050), B.Tech CSE (Data Science & Analytics),
Semester V, IIIT Sonepat
**Submitted to:** Dr. Mukesh Mann, Faculty Incharge – Head, Department of Information
Technology, IIIT Sonepat
**Course:** Data Mining and Visualization (DMV), Section 13 of the Laboratory Manual
**Date of submission (hardcopy):** 8 December 2026

## Assignments

| # | Topic (Table 2 of the manual) | Program | Dataset |
|---|---|---|---|
| 1 | Topic 46 — Manufacturing Linked Incentive (MLI) scheme for the domestic production of firearms | `code/assignment1_mli_firearms.py` | `data/mli_firearms.csv` (720 rows) |
| 2 | Topic 11 — Emerging Trends in cross-border narcotics and arms smuggling | `code/assignment2_arms_smuggling.py` | `data/arms_smuggling.csv` (900 rows) |

Both datasets are synthetic and seeded with the author's roll number
(`np.random.seed(12413050)`), as Section 13 of the manual allows.

## How to run

```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn matplotlib seaborn scipy
cd code
python3 assignment1_mli_firearms.py
python3 assignment2_arms_smuggling.py
```

Each program prints every result quoted in the hardcopy report, writes its dataset
to `data/` and its figures to `figures/`.

## Techniques demonstrated (Section 3 of the manual)

Both assignments demonstrate the full end-to-end course pipeline:

- **Analytics lifecycle & exploration:** problem formulation, hypothesis
  (H0) definition, universe/sample specification, structured (CSV) and
  semi-structured (JSON) data exploration, veracity auditing.
- **Preprocessing & leakage-free pipelines:** missing-value imputation
  (Mean/Median in the main pipeline; k-NN and regression imputation
  demonstrated on a copy), outlier detection (Z-Score & Tukey IQR fences),
  noise smoothing via binning, multi-source schema integration with
  entity/conflict resolution (firm/sector registry merged on a key, a
  duplicated entry resolved), redundancy tests (Pearson r correlation
  heatmap & chi-square test of independence), leakage-free scikit-learn
  pipelines (imputer → scaler → model).
- **Data reduction & transformation:** PCA, k-Means clustering, stratified
  train/test split, Min-Max normalisation, supervised discretisation,
  OLAP cube operations (Roll-Up, Drill-Down, Slice, Dice, Pivot).
- **Visualisation & executive dashboard:** histograms, ECDF, box plots and
  violin plots, correlation heatmap, one-way ANOVA hypothesis testing, and a
  multi-panel executive dashboard following Tufte's principles (high
  data-ink ratio, no chartjunk, small multiples, direct labelling).

## Run on Azure Machine Learning (how it was actually run)

Both programs were run on Azure Machine Learning Studio
([ml.azure.com](https://ml.azure.com)) on 7 December 2026, and the outputs
below reproduced the report numbers exactly. The updated scripts (with the
eight additional Section 3 techniques) were re-run on the same workspace
and compute on 8 December 2026, and the files in `azure/` are the actual
files downloaded from that run (not a verification run on another machine):

1. Sign up at [azure.microsoft.com/free/students](https://azure.microsoft.com/free/students)
   (Azure for Students, $100 credit) and sign in at `ml.azure.com`.
2. Create a workspace: name `Dmv-workspace`, Hub `None`, subscription
   `Azure subscription 1`, new resource group `adityajarwal14-rg`, region
   `East US 2`.
3. Create a compute instance: name `dmv-compute`, CPU, size
   `Standard_DS3_v2` (4 cores, 14 GB RAM, $0.23/hr), auto-shutdown after
   60 minutes of inactivity.
4. In **Notebooks**, upload the two `.py` files from `code/` into
   `Users/adityajarwal14`.
5. Open the **Terminal** on `dmv-compute` (it opens in
   `~/cloudfiles/code/Users/adityajarwal14`) and run:

```bash
python assignment1_mli_firearms.py
python assignment2_arms_smuggling.py
```

No extra installs were needed — the Azure ML environment already has
pandas, scikit-learn and matplotlib. The scripts regenerate `data/` and
`figures/` on the compute instance. **Stop the compute instance when done**
(Compute → `dmv-compute` → Stop) so it does not use credit.

Verified Azure run outputs (7 December 2026):

- **Assignment 1:** output 1,134,834 units (2020) → 1,706,794 units (2025);
  total 8,637,171 units; ANOVA on output by firm type F = 1061.17,
  p = 5.3e-215. Ends with `DONE — Assignment 1 complete.`
- **Assignment 2:** records 105 (2020) → 200 (2025); total estimated value
  Rs 3,955.6 crore; ANOVA on value by border sector F = 0.38, p = 0.82.
  Ends with `DONE — Assignment 2 complete.`

Re-run on 8 December 2026 with the updated scripts (same workspace and
compute) reproduced all of the above and verified the new techniques:
chi-square test of independence — Assignment 1: χ² = 585.00, dof = 4,
p = 2.7e-125; Assignment 2: χ² = 6.68, dof = 8, p = 0.57 — plus OLAP
Slice/Dice/Pivot, the JSON samples and the schema-integration merges.

## Azure work in this repo (`azure/`)

Everything from the Azure run is kept in `azure/`, so the repo shows the
full Azure workflow, not just the code:

- `azure/notebooks/` — the two programs exactly as uploaded to Azure ML
  Studio → Notebooks → `Users/adityajarwal14`
  (`assignment1_mli_firearms.py`, `assignment2_arms_smuggling.py`)
- `azure/outputs/` — the full console output of both programs
  (`terminal_output_assignment1.txt`, `terminal_output_assignment2.txt`).
  These are the actual terminal logs saved on the Azure compute instance
  on 8 December 2026.
- `azure/data/` — the datasets as generated on Azure on 8 December 2026
  (`mli_firearms.csv`, `arms_smuggling.csv`, plus the 5-record JSON samples)
- `azure/figures/` — the charts as generated on Azure on 8 December 2026
  (heatmaps, distributions incl. box plots, actual-vs-predicted, confusion
  matrix, both dashboards)

The files in `azure/` are the actual files downloaded from the Azure run
on 8 December 2026 (workspace `Dmv-workspace`, compute `dmv-compute`).
The code is seeded (`np.random.seed(12413050)`), so a run on any machine
reproduces the same datasets and numbers.

## Headline results (real run outputs)

- **Assignment 1:** Random Forest regression forecasting annual firearms output —
  test R² = 0.9515, RMSE = 1450.5 units (5-fold CV R² = 0.8802). Random Forest
  classifier for output class — test accuracy = 0.9074, F1 (macro) = 0.9065.
- **Assignment 2:** Random Forest classifier flagging high-risk smuggling
  consignments — test accuracy = 0.9593, F1 = 0.9666 (5-fold CV accuracy =
  0.9744). One-way ANOVA on consignment value by border sector: F = 0.38,
  p = 0.82 (no significant difference across sectors).

## Contents

- `code/` — the two complete, commented Python programs
- `data/` — the two generated datasets (CSV), plus a 5-record JSON sample
  for each (`mli_firearms_sample.json`, `arms_smuggling_sample.json`)
- `figures/` — correlation heatmaps, distribution charts (histogram, ECDF,
  violin, box plot), actual-vs-predicted plot, confusion matrix, and the two
  executive dashboards (PNG)
- `../DMV_Assignments_Aditya_Jarwal_12413050.pdf` — the hardcopy report
  (submitted in person to the Office of Dr. Mukesh Mann)
