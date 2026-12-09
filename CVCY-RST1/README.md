# CVCY-RST1 — Blind photo restoration with a LoRA on `timbrooks/instruct-pix2pix`

A LoRA adapter (rank 16) on the frozen `timbrooks/instruct-pix2pix`, empty prompt, **one DDIM step** (t = 999),
trained on one free Colab **Tesla T4** in **1.30 h** with **5.82 GB** peak GPU memory.
Declared post-processing: a wavelet colour fix (`submission/lora/postprocess.py`).

## Results (val, 150 images, seed 0, mean and 95% bootstrap interval)

| System | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ |
|---|---|---|---|---|
| identity (degraded input) | 24.82 [24.37, 25.28] | 0.619 | 0.544 | 0.277 |
| zero-shot base model | 23.08 [22.61, 23.55] | 0.565 | 0.521 | 0.271 |
| classical (NL-means + unsharp) | 25.42 [24.98, 25.88] | 0.684 | 0.429 | 0.251 |
| **ours (LoRA + wavelet fix)** | **25.38 [24.92, 25.85]** | **0.693** | **0.282** | **0.208** |
| ours without the wavelet fix (ablation) | 24.94 [24.51, 25.37] | 0.696 | 0.285 | 0.210 |
| VAE oracle (clean → VAE → clean, approximate ceiling, reference) | 27.69 [27.10, 28.30] | 0.790 | 0.060 | 0.047 |

Full table with all intervals: `results.csv`. Paired differences on the same images: `results_paired.csv`.
5 inference seeds: PSNR std 0.011 dB (`results_seeds.csv`). Inference: 0.58 s/image on a T4.
The report is `report.pdf`.

**Ship decision:** ship where perceptual quality matters, but not as the default for every image until the lightly-degraded failure (PSNR below the input on 50/150 images) is handled.

## Folder

| Path | Content |
|---|---|
| `train.ipynb` | The whole GPU pipeline, executed on Colab with its outputs: setup → data → LoRA training → export → inference → baselines → scoring |
| `data_analysis.ipynb` | Task 1 (degradation analysis, data issues) and Task 4 (failure analysis, metric disagreement), CPU only, executed with outputs |
| `submission/lora/` | `pytorch_lora_weights.safetensors` (the trained LoRA) and `postprocess.py` (declared post-processing) |
| `infer.py` | Restore a folder of images (empty prompt, 1 DDIM step, seed, post-processing on/off) |
| `evaluate.py` | PSNR / SSIM / LPIPS / DISTS per image + mean with 95% bootstrap interval |
| `baselines.py` | classical (tuned on 50 train pairs), zero-shot base model, VAE oracle |
| `paired.py` | Paired bootstrap differences (ours vs each system) and seed spread |
| `val_outputs/` | Our restored val images, seed 0 (+ `_inference_settings.json`) |
| `results.csv`, `results_paired.csv`, `results_seeds.csv`, `results/per_image_*.csv` | All scores |
| `classical_params.json` | Classical baseline parameters picked on train pairs (`h=10`, `amount=0.6`) |
| `logs/` | `config.json`, `train_log.csv`, `eval_log.csv`, `train_summary.json` (wall-clock, peak memory), `train_curves.png` |
| `figures/` | Report figures. `fig_train_curves.png` is a copy of `logs/train_curves.png`; the other four are saved by `data_analysis.ipynb` |

## Data

Put the task dataset in `data/` next to this README:
`data/train/{clean,degraded}`, `data/val/{clean,degraded}`, `data/test/degraded` (512×512 PNG).
`train.ipynb` Cell 3 downloads it automatically from the task link.

## How to reproduce every number

**GPU part — Google Colab, runtime “T4 GPU”.** Open `train.ipynb` and run all cells in order
(Cell 2 installs the pinned versions from `requirements.txt`). It writes to Google Drive `MyDrive/RST1`
and resumes from the last checkpoint if Colab disconnects. The individual steps are also plain commands:

```bash
# inference (our system, and the same model without post-processing for the ablation)
python infer.py --lora submission/lora --input data/val/degraded --out val_outputs     --seed 0
python infer.py --lora submission/lora --input data/val/degraded --out val_outputs_raw --seed 0 --post none

# baselines
python baselines.py tune_classical --train data/train --params classical_params.json
python baselines.py classical  --input data/val/degraded --out baselines/classical --params classical_params.json
python baselines.py zeroshot   --input data/val/degraded --out baselines/zeroshot
python baselines.py vae_oracle --input data/val/clean    --out baselines/vae_oracle

# seed spread
for s in 1 2 3 4; do python infer.py --lora submission/lora --input data/val/degraded --out seeds/seed$s --seed $s; done

# scores -> results.csv, results_seeds.csv, results/per_image_*.csv
python evaluate.py --gt data/val/clean --out results.csv --systems \
    identity=data/val/degraded classical=baselines/classical zeroshot=baselines/zeroshot \
    ours=val_outputs ours_no_post=val_outputs_raw vae_oracle=baselines/vae_oracle
python evaluate.py --gt data/val/clean --out results_seeds.csv --systems \
    seed0=val_outputs seed1=seeds/seed1 seed2=seeds/seed2 seed3=seeds/seed3 seed4=seeds/seed4

# test-set outputs (no ground truth)
python infer.py --lora submission/lora --input data/test/degraded --out test_outputs --seed 0
```

**CPU part — any machine.**

```bash
pip install numpy pandas scipy scikit-image matplotlib pillow jupyter
python paired.py                                                    # -> results_paired.csv + seed spread
jupyter nbconvert --to notebook --execute --inplace data_analysis.ipynb   # Task 1 + Task 4 figures and numbers
```

`data_analysis.ipynb` needs `data/` (above), `results/` and `val_outputs/`.

## Inference protocol (as required)

```python
pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained("timbrooks/instruct-pix2pix", torch_dtype=torch.float16, safety_checker=None).to("cuda")
pipe.load_lora_weights("submission/lora")
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")   # 1 step starts at t=999
out = pipe("", image=degraded, num_inference_steps=1, guidance_scale=1.0, image_guidance_scale=1.0,
           generator=torch.Generator("cuda").manual_seed(0)).images[0]
out = postprocess(out, degraded, "wavelet")        # submission/lora/postprocess.py
```

- Base model weights are frozen; only the LoRA is trained (≈16 M parameters on attention, feed-forward, ResNet convs and `conv_in`).
- Prompt is always `""`.
- Post-processing (declared): the output's lowest-frequency band (global colour/brightness) is replaced by the degraded input's; no learned component.

## Notes

- Run all commands from inside `CVCY-RST1/`: `infer.py` imports the post-processing from the relative path `submission/lora`.
- Hyper-parameters were fixed from a few earlier exploratory runs before this final run; those runs are not part of this repository.
- `a_wins` in `results_paired.csv` is the share of images where system a has the larger value. For LPIPS and DISTS lower is better, so `a_wins = 0.0` means a is better on every image.
- The wall-clock of 1.30 h covers the training loop only.
- Peak 5.82 GB is `torch.cuda.max_memory_allocated`.
- `ckpt.pt` (training checkpoint), `val_outputs_raw/`, `seeds/`, `baselines/` and `test_outputs/` are not included to keep the repository small; the commands above regenerate them.
