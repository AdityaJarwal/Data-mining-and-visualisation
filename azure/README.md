# Azure work in this repo (`azure/`)

This folder holds only the terminal logs from the Azure Machine Learning
run (workspace `Dmv-workspace`, compute `dmv-compute`, 8 December 2026)
— the re-run of the updated scripts with all eight additional Section 3
techniques. These are the real Azure logs, downloaded from the compute
instance, not copies from a verification run on another machine.

- `outputs/` — the full terminal logs saved on the compute instance
  (`terminal_output_assignment1.txt`, `terminal_output_assignment2.txt`).
  Both end with their `DONE — Assignment N complete.` line.

The programs, datasets and figures from that run live at the repo root in
`code/`, `data/` and `figures/` — the old duplicate copies under
`azure/notebooks/`, `azure/data/` and `azure/figures/` were removed, since
they were byte-identical to the root files.

The code is seeded (`np.random.seed(12413050)`), so the datasets and
headline numbers are identical on any machine: Assignment 1 test R² =
0.9515, classifier accuracy = 0.9074; Assignment 2 classifier accuracy =
0.9593.
