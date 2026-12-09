# Cyshield — Computer Vision Engineer technical tasks

| Folder | Task | Start here |
|---|---|---|
| [`CVCY-RST1/`](CVCY-RST1/) | Blind photo restoration: a one-step LoRA on `timbrooks/instruct-pix2pix` (empty prompt), trained on one Colab T4 | `CVCY-RST1/README.md`, `CVCY-RST1/report.pdf` |
| [`CVCY-DBG2/`](CVCY-DBG2/) | Independent audit of a vendor's cattle re-identification model, operating point and memo for the farm manager | `CVCY-DBG2/README.md`, `CVCY-DBG2/report.pdf` |

Each folder has its own README with the setup and the command that reproduces every number in its report.

**Datasets are not included.**

- **RST1:** put the task dataset in `CVCY-RST1/data/`. `train.ipynb` downloads it automatically.
- **DBG2:** the notebook reads the task kit from `KIT_DIR`. See `CVCY-DBG2/README.md`.
