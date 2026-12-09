# CVCY-DBG2 — Independent Audit of the HerdID Cattle Re-Identification Model

Everything in this audit runs on CPU in **about 6–7 minutes on a laptop** from a single, self-contained Jupyter Notebook (`audit.ipynb`) using `embeddings/embeddings.npy` and `data/metadata.csv` (images are read only to render visual evidence of data issues vs. model failures).

## 1. Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 2. Reproduce Every Number, Table, CSV, and Figure (One Command)

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace audit.ipynb
```

Or open `audit.ipynb` interactively in Jupyter / VS Code / Colab and click **Run All**.

### Live Adaptation Switches (Cell 1 or Environment Variables)

Every assumption can be edited at the top of Cell 1 in `audit.ipynb` or overridden directly from the command line:

```bash
# Example: stricter 1% false-accept target and k=3 registration passages
MAX_FPIR=0.01 K_REG=3 .venv/bin/jupyter nbconvert --to notebook --execute --inplace audit.ipynb

# Example: evaluate on a brand-new dataset folder or test a fixed threshold
KIT_DIR=/path/to/new_kit FIXED_THR=0.55 .venv/bin/jupyter nbconvert --to notebook --execute --inplace audit.ipynb
```

| Variable | Default | Description |
|---|---|---|
| `KIT_DIR` | `../../CVCY-DBG2_kit/CVCY-DBG2` | Path to kit directory (`data/`, `embeddings/`, optional `vendor/`; without `vendor/` the vendor checks are skipped and those claims become "cannot be checked") |
| `K_REG` | `5` | Chronological early passages used to build each registered cow's template |
| `UNKNOWN_FRAC` | `0.30` | Share of unseen cows left unregistered per simulated herd |
| `MAX_MIR` | `0.01` | Target max wrong-cow rate (`<= 1%`) |
| `MAX_FPIR` | `0.05` | Target max unregistered false-accept rate (`<= 5%`) |
| `FUSION` | `single` | `single` (1 frame/passage) or `mean` (average all frames in a passage) |
| `CLEAN_LABELS` | `1` | `1` applies verified label/identity fixes; `0` runs on raw metadata |
| `FIXED_THR` | `""` | Optional fixed cosine threshold override |
| `N_HERDS` | `150` | Number of random herds simulated at the gate |
| `N_BOOT` | `150` | Animal-cluster bootstrap resamples for the gate-rate 95% CIs |
| `SEED` | `42` | Random seed for herds, bootstrap and cross-validation |

## 3. Deliverables

| File | Description |
|---|---|
| `audit.ipynb` | Self-contained notebook reproducing every number, plot, and CSV (outputs kept) |
| `claims.csv` | Verdicts (`supported`, `contradicted`, `cannot be checked`) + code/numerical evidence for every vendor claim |
| `data_issues.csv` | Affected IDs, issue description (separating data bugs from model failures), and evidence |
| `report.pdf` (`report.md`) | Concise audit report (<= 5 pages) including the 1-page Farm Manager Memo |
| `figures/` | Score histograms, data-issue vs. model-failure visual evidence, operating-point curves, and herd-size scaling |
| `summary_numbers.json` | Machine-readable dump of all numbers cited in `report.pdf` |
