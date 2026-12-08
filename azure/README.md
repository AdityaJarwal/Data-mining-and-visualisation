# Azure work in this repo (`azure/`)

This folder holds the actual files downloaded from the Azure Machine
Learning run (workspace `Dmv-workspace`, compute `dmv-compute`,
8 December 2026) — the re-run of the updated scripts with all eight
additional Section 3 techniques. These are the real Azure files, not
copies from a verification run on another machine.

- `notebooks/` — the two programs exactly as uploaded to Azure ML Studio →
  Notebooks → `Users/adityajarwal14`
  (`assignment1_mli_firearms.py`, `assignment2_arms_smuggling.py`)
- `outputs/` — the full terminal logs saved on the compute instance
  (`terminal_output_assignment1.txt`, `terminal_output_assignment2.txt`).
  Both end with their `DONE — Assignment N complete.` line.
- `data/` — the datasets as generated on Azure (`mli_firearms.csv`,
  `arms_smuggling.csv`, plus the 5-record JSON samples)
- `figures/` — the charts as generated on Azure (heatmaps, distributions
  incl. box plots, actual-vs-predicted, confusion matrix, both dashboards)

The code is seeded (`np.random.seed(12413050)`), so the datasets and
headline numbers are identical on any machine: Assignment 1 test R² =
0.9515, classifier accuracy = 0.9074; Assignment 2 classifier accuracy =
0.9593.
