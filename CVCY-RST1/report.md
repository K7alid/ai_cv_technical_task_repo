---
title: "CVCY-RST1 — Blind photo restoration with a one-step LoRA on instruct-pix2pix"
---

## Summary

- **System.** A rank-16 LoRA on the frozen `timbrooks/instruct-pix2pix`, empty prompt, **one DDIM step** (t = 999), plus a declared wavelet colour fix. Trained on one Colab Tesla T4: **1.30 h wall-clock (training loop), 5.82 GB peak GPU memory**, 1,500 steps. Inference 0.58 s/image.
- **Result on val (150 images).** PSNR **25.38 dB [24.92, 25.85]**, SSIM **0.693**, LPIPS **0.282**, DISTS **0.208**. Against the degraded input: +0.56 dB PSNR [0.33, 0.79] and −0.26 LPIPS. Against the tuned classical baseline: **PSNR is a tie** (−0.04 dB [−0.18, +0.09]), **LPIPS is much better** (−0.147 [−0.156, −0.137], better on 99% of images).
- **How far we got.** We closed ~19% of the PSNR gap and ~54% of the LPIPS gap between the input and the VAE oracle (an approximate ceiling for outputs decoded through this VAE, used as a reference).
- **Main failure modes.** On lightly degraded images the model *re-draws* details (PSNR drops on 50/150 images). On very noisy or heavily compressed images it *erases* fine texture (high LPIPS). Each metric catches the failure the other one misses.
- **Ship decision.** Ship it where perceptual quality matters, but not as the default for every image yet. It looks clearly better than the classical filter (LPIPS −0.147 [−0.156, −0.137], DISTS also better) at the same PSNR (−0.04 dB [−0.18, +0.09], a tie), and it runs in 0.58 s/image on a T4. But it makes 50 of 150 images worse than the input by PSNR: the lightly degraded ones, where it invents detail. Before it becomes the default, this failure needs a fix, for example skipping or blending lightly degraded images.

## 1. Task 1 — What the degradation is

Code: `data_analysis.ipynb` Cells 1–5 (CPU). All 2,500 train and 150 val pairs; test has no clean images.

**What.** Side-by-side inspection shows blur (fine detail lost), strong colour noise, and compression artefacts (blocky colour patches) on some images. Faces, hair, fur and text suffer most because their information is in fine detail.

**How severe (PSNR of degraded vs clean).** Train mean 24.74 dB (std 2.86, 5–95% range 20.4–29.6, min 16.5, max 37.2); val mean 24.82 dB (std 2.85). The degradation is strong and varies a lot from image to image.

**What it is made of.** For each pair we measured a transfer function H(f) per frequency ring (cross-spectrum / clean power). *Blur* is the bandwidth where H < 0.5; *noise* is the std of (degraded − clean filtered by H).

- **Blur.** Bandwidth median 0.12 cycles/pixel, so detail smaller than ~8 px is mostly lost. Blur is present in almost every image; only 8 of 2,650 images are nearly sharp (H never drops below 0.5).
- **Noise.** Median 7.5 grey levels, range 1.6–24. It varies much more between images than blur does.
- **The two are nearly independent** (Spearman 0.13). Noise drives PSNR more than blur does (Spearman PSNR vs noise −0.60, PSNR vs bandwidth +0.29).

![Blur and noise per image (right: colour = PSNR)](figures/fig_blur_noise.png){width=100%}

**Are the splits consistent?** We used a no-reference measure on the degraded images (fine-texture energy) and compared the splits with a KS test:

- **Train vs test:** p = 0.23, no evidence of a shift.
- **Train vs val:** p = 0.059, borderline. Val is very slightly grainier (mean 3.16 vs 2.99), consistent with the near-identical PSNR means.

**Data issues.**

| Check | Result |
|---|---|
| Files vs metadata | All splits complete: no missing or extra files. |
| Duplicates (16×16 thumbnail correlation over all 2,900 images) | **None.** The top pair (0.948) is two *different* scenes with the same sky-over-ground layout, checked by eye. |
| Misalignment (best of 25 shifts of ±2 px, whole image) | **0 pairs.** |
| Brightness changed by > 3 grey levels | **35 pairs** (31 darker; worst `train_02127`, −11), partly explained by clipping: noise on pure-white areas can only go down. |
| Clean images with > 5% pure black/white pixels | **131.** The ground truth itself has no detail there (worst `train_02127`: 73%). |

## 2. Task 2 — Baselines and why

| Baseline | Question it answers |
|---|---|
| **identity** (return the input) | The floor. Is restoring better than doing nothing? |
| **classical**: NL-means + unsharp mask; `h` ∈ {6, 10, 14} × amount ∈ {0, 0.6, 1.0} tuned on 50 *train* pairs → h = 10, amount = 0.6 | Is a learned model needed at all, or does a cheap CPU filter do the same? |
| **zero-shot** base instruct-pix2pix (empty prompt, 20 steps, CFG 7.5 / 1.5) | Does the gain come from our training, or could the base model already do it? |
| **VAE oracle** (clean → VAE → clean) | Approximate ceiling (reference). Every output passes through this VAE decoder. |

Zero-shot is *worse than doing nothing* (23.08 dB). The base model edits the image instead of restoring it, so the gain comes from the LoRA.

## 3. Task 3 — Method and training

Code: `train.ipynb` (executed, outputs kept).

**One-step model.**

- The scheduler is DDIM with `timestep_spacing="trailing"`, so one step starts at t = 999. This is asserted in the code.
- The UNet sees pure noise and the degraded-image latent, and predicts ε. One DDIM update gives the clean latent.
- We wrote that update as tensor ops so gradients flow through it. It is checked against `scheduler.step` (max difference < 1e-4), so **training and inference run exactly the same computation**.
- One step means 20× fewer sampling steps than the default sampler (1 instead of 20, and no CFG). It is also nearly deterministic (seed spread 0.01 dB).

**LoRA.**

- Rank 16, alpha 16, about **15.95 M trainable parameters**, kept in fp32. The base model stays frozen in fp16.
- Targets: attention (q, k, v, out, proj), feed-forward, ResNet convolutions, time embedding and `conv_in`. Restoration is local detail work, so the convolutions matter, not only attention.

**Loss.** latent MSE + pixel MSE + 0.3 · LPIPS-VGG. The two pixel-space terms are computed on a random 256×256 crop, decoded through the VAE with gradients.

- **Latent MSE** is cheap but does not fully control the decoded image.
- **Pixel MSE** directly targets PSNR, but it favours blur.
- **LPIPS** brings back detail. We used a weight of 0.3 and did not tune it on val.
- We train with LPIPS-**VGG** but evaluate with LPIPS-**Alex**, and DISTS (never trained on) also improves. This shows the gain is not metric gaming.

**Optimisation.**

- AdamW, lr 1e-4, 100 warm-up steps, then cosine decay to 10%. Batch 4, 1,500 steps (≈ 2.4 epochs), gradient clipping 1.0.
- fp16 autocast with GradScaler. Gradient checkpointing on the UNet and VAE.
- Random flips and 90° rotations, applied identically to both images (blur and noise have no orientation).
- An atomic checkpoint is saved to Drive every 250 steps, with automatic resume.

**Training log.** The loss fell from 0.60 to about 0.34. The LPIPS term fell from 0.58 to 0.39.

| Step | 250 | 500 | 750 | 1000 | 1250 | 1500 |
|---|---|---|---|---|---|---|
| PSNR on 25 val images (no colour fix) | 23.97 | 24.82 | 25.11 | 25.10 | 25.20 | 25.28 |

The curve flattens after 750 steps. This monitor is for training health only: it uses the first 25 val images (easier than average: input PSNR 25.39 dB vs 24.82 dB on all 150) and no post-processing.

**Honesty notes.**

- Hyper-parameters were fixed from a few earlier exploratory runs before this final run; those runs are not part of this repository.
- We trained **once**. The seed spread below covers inference seeds, not training seeds.

![Training curves](figures/fig_train_curves.png){width=80%}

## 4. Task 4 — Evaluation

Code: `evaluate.py`, `paired.py`, `data_analysis.ipynb` Cells 6–8.

**Metrics.**

- **PSNR:** on RGB.
- **SSIM:** Gaussian σ = 1.5, per channel.
- **LPIPS:** Alex, v0.1.
- **DISTS.**

All are computed per image. Means carry a 95% percentile bootstrap interval over images (10,000 resamples, seed 0).

### 4.1 Uncertainty

| System | PSNR | SSIM | LPIPS | DISTS |
|---|---|---|---|---|
| identity | 24.82 [24.37, 25.28] | 0.619 [0.596, 0.641] | 0.544 [0.522, 0.565] | 0.277 [0.269, 0.284] |
| zero-shot | 23.08 [22.61, 23.55] | 0.565 [0.541, 0.589] | 0.521 [0.501, 0.541] | 0.271 [0.263, 0.279] |
| classical | 25.42 [24.98, 25.88] | 0.684 [0.665, 0.702] | 0.429 [0.410, 0.447] | 0.251 [0.244, 0.258] |
| **ours** | **25.38 [24.92, 25.85]** | **0.693 [0.672, 0.714]** | **0.282 [0.266, 0.298]** | **0.208 [0.201, 0.215]** |
| ours, no colour fix | 24.94 [24.51, 25.37] | 0.696 [0.675, 0.716] | 0.285 [0.269, 0.301] | 0.210 [0.202, 0.217] |
| VAE oracle | 27.69 [27.10, 28.30] | 0.790 [0.771, 0.808] | 0.060 [0.056, 0.065] | 0.047 [0.045, 0.050] |

**Paired comparisons.** The per-system intervals overlap because images differ a lot in difficulty. We therefore bootstrap the **per-image difference** between two systems, which cancels image difficulty. If the interval excludes 0, the difference is real.

| ours − X | PSNR | SSIM | LPIPS | DISTS |
|---|---|---|---|---|
| identity | +0.56 [0.33, 0.79] | +0.075 [0.056, 0.095] | −0.262 [−0.279, −0.244] | −0.069 [−0.076, −0.063] |
| classical | **−0.04 [−0.18, +0.09] (tie)** | +0.010 [0.002, 0.017] | **−0.147 [−0.156, −0.137]** | −0.043 [−0.047, −0.038] |
| zero-shot | +2.30 [1.89, 2.76] | +0.128 [0.108, 0.150] | −0.240 [−0.258, −0.221] | −0.063 [−0.071, −0.056] |

**Seeds.** Five inference seeds give PSNR 25.395 ± 0.011 and LPIPS 0.282 ± 0.001. The uncertainty comes from *which images* are in val (±0.47 dB), not from the seed.

### 4.2 Controlled ablation — the wavelet colour fix

Same LoRA, same seed, same images; only the post-processing changes.

| Metric | Effect of the fix | Images it helps |
|---|---|---|
| PSNR | **+0.45 dB [0.38, 0.53]** | 97% |
| LPIPS | −0.003 [−0.004, −0.002] | 85% |
| SSIM | **−0.0025 [−0.0051, −0.0003]** | 75% |

The fix helps SSIM on most images, but a few images lose up to 0.11 SSIM, and those pull the mean down. A likely cause: the low band is copied from the degraded input, so on very noisy or blocky inputs large colour blotches come back. This is a hypothesis, not tested. We keep the fix.

### 4.3 Failure analysis

Our PSNR is **lower than the input's on 50 of 150 images**. Splitting val into thirds by the noise level measured in Task 1:

| Noise level | Input PSNR | Ours | PSNR gain | LPIPS gain |
|---|---|---|---|---|
| low | 27.13 | 27.00 | **−0.13** | +0.20 |
| mid | 24.50 | 24.79 | +0.30 | +0.26 |
| high | 22.85 | 24.35 | **+1.51** | +0.32 |

**Failure 1 — it invents (lightly degraded images).** The model applies the same strength to every image, so near-clean inputs get re-drawn. On `val_00074`, thin railings become wavy, misplaced edges. On `val_00140`, turquoise details turn brown and leaf texture is invented. On `val_00147`, the background becomes painterly. A sharp edge in the wrong place costs PSNR twice, so PSNR falls by 2.5–3.3 dB while LPIPS still improves.

![Failure 1: biggest PSNR loss vs the input (full output, then zoom: degraded / ours / clean)](figures/fig_failure_invents.png){width=60%}

**Failure 2 — it erases (very noisy or heavily compressed images).** Here the information is gone from the input. The model removes the noise and compression patches but outputs an over-smooth "average": water ripples and pole markings disappear on `val_00129`, fur and eyelashes on `val_00127`, rock texture and small faces on `val_00073`. PSNR improves while LPIPS stays the worst in val. The same smoothing shows in the best cases (+5 dB on `val_00056`, `val_00083`, `val_00139`): structure returns, but fur and crumb texture do not, and a few blotches are invented.

![Failure 2: worst LPIPS](figures/fig_failure_erases.png){width=60%}

### 4.4 Metric disagreement and the chosen trade-off

The metrics disagree. Against the classical baseline we win on 51% of images by PSNR (a coin flip), 65% by SSIM, **99% by LPIPS** and 95% by DISTS. Against the input, LPIPS improves on all 150 images but PSNR on only 100. Over all images the two gains are correlated (Spearman 0.70), so both metrics agree that noisy images benefit most; they disagree on the low-noise images.

![Left: PSNR gain vs LPIPS gain per image (colour = noise). Right: what the colour fix does per image](figures/fig_metric_disagreement.png){width=75%}

This is the perception–distortion trade-off: a sharper, more realistic output moves away from the pixel-exact average.

**Our choice: do not lose PSNR to the best classical baseline, and take as much perceptual quality as possible on top.**

- **LPIPS weight stays at 0.3.** We expect a larger weight to look sharper but invent more and lose PSNR (not tested). For restoration, fidelity to the input matters more than looks.
- **Keep the colour fix.** It costs 0.0025 SSIM on the mean and gains 0.45 dB.

**Limitations and next steps.**

- The model does not know how strongly an image is degraded, which causes Failure 1. Next steps: condition on a severity estimate, or blend output and input by estimated noise.
- There is one training run, so the training-seed variance is unknown.
- The val-set result is a 150-image estimate (±0.47 dB).

## Reproducibility

`README.md` lists one command per number. GPU steps (`train.ipynb`, `infer.py`, `baselines.py`, `evaluate.py`) run on a Colab T4 with pinned versions. `paired.py` and `data_analysis.ipynb` run on a CPU.
