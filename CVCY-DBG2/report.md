# Independent Audit of the HerdID Cattle Re-Identification Model (CVCY-DBG2)

Every number, table, CSV (`claims.csv`, `data_issues.csv`), and figure in this report is reproduced by executing `audit.ipynb` (`jupyter nbconvert --to notebook --execute --inplace audit.ipynb`, fixed seed `42`). Confidence intervals (95% CI) use animal-cluster bootstrapping; prediction intervals (95% Herd PI) give the 2.5th–97.5th percentile spread across individual simulated herds.

## 1. Executive Summary

- **Vendor numbers are arithmetic on training cows, not new cows.** Re-running `vendor/evaluate.py` reproduces the vendor's exact numbers (`99.70%` rank-1, `0.17%` EER, threshold `0.2751`), but `vendor/prepare_data.py:27` splits *images* (`stratify=meta["animal_id"]`) rather than *animals*: **94/94 test cows were trained on**, and **405/657 (61.6%) test images come from a video in which the same cow is also in training** (485/657 share a video with any training cow).
- **True unseen-animal error is ~29× higher.** On the **47 truly unseen cows** (after fixing verified identity bugs; `2,245` images, `1,181` passages), pairwise verification EER is **4.80%** (95% CI: `3.62%–6.08%`), not `0.2%`. At the vendor's recommended `t = 0.28`, **81.9% of passages by unregistered animals are falsely logged as a herd cow**, and **2.63%** of registered passages are logged to the wrong cow.
- **Recommended operating point (`t = 0.64`).** Selected via repeated 2-fold cross-validation over unseen cows with a safety margin against small-sample optimism. For a herd of ~33 cows, `t = 0.64` logs **72.6%** of registered passages automatically (Herd PI: `69.0%–76.6%`) and sends **27.1%** to manual check. On new animals the farm should expect **about 6% of unregistered passages falsely accepted** (held-out CV estimate `6.15%`, which is above the 5% target; in-sample `2.97%`) and **about 0.45% wrong-cow logs** (held-out; in-sample `0.24%`).

## 2. Task 1 — Vendor Report Audit (`claims.csv`)

| Vendor Claim | Verdict | Evidence |
|---|---|---|
| Single top-down image, no tags; Holstein-Friesian | **Supported** | Each embedding is computed from one image (`vendor/embed.py:35-37`: batches of single images, no multi-frame fusion); Cows2021 Holstein-Friesian top-down parlour crops. |
| ResNet-50 + ArcFace, 256-d L2-normalised, cosine similarity | **Supported** | `vendor/model.py:10-31`, `config.yaml:11-20`; norms in `[0.9999999, 1.0000001]`. (`model.pt` omitted from kit.) |
| Trained on 3,061 images / 94 cows; 657 test images / 94 cows | **Supported** | `vendor/splits.csv` matches (`3,061` train, `657` val, `657` test); 7 of 101 cows in `train_animals.txt` dropped by `min_images=10`. |
| Rank-1 `99.7%`, verification EER `0.2%`, EER threshold `0.28` | **Supported** *(on leaked split)* | Reproduced `99.70%` (`655/657`), EER `0.17%`, EER threshold `0.2751` (`evaluate.py:36-42`, picked on the test set itself). |
| **Test animals never seen in training; reflects new cows** | **Contradicted** | `prepare_data.py:27` splits images stratified by `animal_id`: **94/94 test cows are training cows**, and `405/657` test images share a video with the same cow in training; unseen-cow EER is **4.80%**. |
| New animals registered from a few images, no retraining | **Supported** | Template matching needs no retraining. The vendor never tested it, so we did (Cell 4 design variants, 47 unseen cows): `k = 5` registration passages give CIR `82.5%`, `k = 1` gives `58.0%` (each at its own threshold meeting MIR≤1%, FPIR≤5%). |
| **At threshold `0.28` false matches stay below `2%`** | **Contradicted** | True only on training cows (`0.16%`). On unseen cows at `0.28`: pairwise FAR is **4.91%**, gate FPIR is **81.9%**, wrong-cow MIR is **2.63%**. |
| Robust to lighting changes, including outdoor pasture | **Cannot be checked** | All `6,751` images come from 1 indoor lane over 27 days (`2020-02-05..03-07`), midday `12:13–15:05` only; zero outdoor images. |
| Supports herds of up to 500 cows | **Cannot be checked** | Only 47 unseen cows available; `1-(1-p)^N` scaling at `t=0.64` projects **43.2% FPIR** at `N=500` (FPIR≤5% would need `t≈0.725`). |

![](figures/fig1_score_distributions.png){width=82%}

## 3. Task 3 — Data Inspection: Data Bugs vs. Model Failures (`data_issues.csv`)

We screened embeddings for between-ID collisions and within-ID splits, then **verified every flagged case visually** so label errors are cleanly separated from genuine model failures:

| Affected IDs | Type | Finding & Handling |
|---|---|---|
| `img_01714` (labelled `cow_095`) | **Data bug** (mislabel) | Cosine `0.011` to `cow_095` vs `0.964` to `cow_001`; identical coat spots (`fig2`). Relabelled to `cow_001`. |
| `cow_115` & `cow_068` (`20+24` imgs) | **Data bug** (duplicate ID) | Centroid cosine `0.985` (99.9th pct of all pairs is `0.599`), 0 shared dates, identical spots. Because `cow_068` is a **training cow**, `cow_115` was seen in training and is removed from unseen evaluation. |
| `cow_136` & `cow_081` (`25+17` imgs) | **Data bug** (duplicate ID) | Centroid cosine `0.905`, `cow_136` ends Feb 19 and `cow_081` starts Feb 21; same coat. Merged into `cow_081`. |
| `cow_083` (`107` imgs), `cow_056` (`4` imgs) | **Data bug** (2 cows / 1 ID) | `cow_083` splits `51/56` with cross-cosine `0.093`, and `vid_2029` shows both coats under `cow_083`; `cow_056` splits `2/2` (`0.062`). Excluded. *(Cleaning lowers unseen EER from `6.55%` to `4.80%`: uncleaned labels penalise the model falsely.)* |
| `1,767` passages with > 1 image (`4,934` images) | **Data structure** | The kit has `2,492` videos and `3,584` passages `(animal_id, video_id)`. `18.9%` (`1,041/5,508`) of same-passage image pairs have cosine `> 0.95`; the passage must be the evaluation unit. |
| Darkest 20% of images (black coats) | **Model failure** | Labels are visually true (`fig2`), yet nearest-centroid error is **2.14% vs 0.23%** on brightest 20% (**~9× worse**). |
| `1,357` rotated crops (`>=5%` black pad) | **Model / pipeline failure** | Error **2.16% vs 0.35%** unpadded (**~6× worse**). *Hypotheses, not tested:* `vendor/model.py:40-46` also squashes `2.28:1` crops to `224×224` and applies independent H/V flips (mirror-image coats). |

![](figures/fig2_data_issues.png){width=72%}

## 4. Task 2 & Task 4 — Farm-Gate Evaluation, Operating Point & Herd Growth

**Evaluation design (`audit.ipynb` Cell 4).** (1) **Unseen cows only** (`47` clean cows), matching farm deployment. (2) **Chronological passage unit**: 1 frame per `(animal_id, video_id)` so gallery and probe never share a video. (3) **Realistic registration**: across `150` random herds, `70%` of cows (~33 cows; 5 cows with ≤ 5 passages can only be visitors) are registered from their **first `k = 5` chronological passages** (L2-normalised mean template), and later passages are known probes; `30%` are **unregistered visitors**. (4) **Outcomes**: Correct Auto-Log (**CIR**), Manual Check (**REJ**), Wrong Cow (**MIR**), and Unregistered False Accept (**FPIR**). *What did not work:* single-passage registration (`k = 1`) dropped CIR from `82.5%` to `58.0%`, and max-over-gallery scoring dropped CIR to `70.9%`; averaging all frames per passage (`FUSION=mean`) lifted CIR to `87.6%` if multi-frame capture is enabled.

| Threshold Setting (Unseen Cows, Herd ~33, k = 5) | CIR (Auto-Log) | REJ (Manual) | MIR (Wrong Cow) | FPIR (Unknown Logged) | Pairwise FAR / FRR |
|---|---|---|---|---|---|
| `t = 0.280` (Vendor recommendation) | 97.2% | 0.2% | **2.63%** `[1.2%–3.7%]` | **81.9%** `[68.3%–94.7%]` | 4.91% / 4.7% |
| `t = 0.590` (Plain in-sample rule: MIR≤1%, FPIR≤5%) | 82.5% | 17.0% | 0.47% | 4.97% *(CV held-out: **8.1%**)* | — |
| **`t = 0.640` (Ours: 2-Fold CV safety margin)** | **72.6%** (CI `65.2–79.8%`, PI `69.0–76.6%`) | **27.1%** | 0.24% (PI `0.00–0.42%`) *(CV held-out: **0.45%**)* | 2.97% (CI `0.0–15.5%`, PI `0.0–12.5%`) *(CV held-out: **6.15%**)* | **0.03% / 61.3%** |

**Why `t = 0.64` instead of `0.59`?** Corrupting milk/health logs (`MIR`, `FPIR`) costs far more than a 10-second manual check (`REJ`), so we target `MIR <= 1%` and `FPIR <= 5%`. In **50 repeated 2-fold splits over unseen cows**, picking the plain threshold on Half A (`~0.59`) yielded **8.07% FPIR** on held-out Half B due to small-sample selection optimism (*winner's curse*). Requiring a `0.6×` safety margin during selection picks **`t = 0.64`** (held-out FPIR `6.15%`, held-out MIR `0.45%`). The margin removes most of the optimism but not all: the held-out FPIR is still above the 5% target, so **the farm should expect about 6% false accepts of unregistered animals, not 3%**. We keep `t = 0.64` and say this plainly; a stricter threshold would cost more automatic logging, and the held-out estimate itself comes from only 47 cows. *(Pairwise FRR is `61.3%` because 1-to-1 image matching is noisy; the 5-passage mean template lifts gate CIR to `72.6%`.)*

**Herd growth (`1 - (1 - p)^N`).** Each unregistered passage faces `N` templates; with single-template false-match rate $p(t)$ measured over all `39,827` cross-cow `(passage, template)` pairs, herd false acceptance follows $\text{FPIR}(N, t) = 1 - (1 - p(t))^N$. This assumes the `N` templates act independently; it matches direct simulations for $N \le 30$ (Figure 3, right). We report FPIR only: the same formula's wrong-cow (MIR) part was never checked against simulation and disagreed with it (1.04% at N=25 vs 0.24% simulated), so we dropped it.

| Registered Herd Size `N` | 25 | 50 | 100 | 150 | 200 | 500 |
|---|---|---|---|---|---|---|
| **FPIR at fixed `t = 0.64`** | 2.8% | 5.5% | **10.7%** | **15.6%** | **20.2%** | **43.2%** |
| **`t` for FPIR≤5% / CIR there (measured, herd ~33)** | 0.590 / 82.5% | 0.650 / 69.8% | 0.670 / 63.5% | 0.680 / 61.4% | 0.705 / 52.7% | 0.725 / 44.2% |
| **Impostor scores ≥ that `t` (of 39,827)** | 81 | 36 | 20 | 13 | 10 | 4 |

The adjusted thresholds are in-sample, like the 0.59 rule, so on new animals they will be optimistic; for large `N` they rest on very few measured impostor scores (last row), so treat them as lower bounds.

![](figures/fig3_operating_point_and_herd_growth.png){width=82%}

<div class="page-break"></div>

# Memo to the Farm Manager: HerdID Parlour-Gate Audit

**Recommendation: NO-GO for unsupervised automatic logging as sold. GO only for a supervised shadow pilot at threshold `0.64` under the conditions below.**

### 1. Why We Cannot Pay for Automatic Deployment Today
Our independent audit confirmed that the vendor's `99.7%` accuracy and `0.2%` error were **measured on the exact same 94 cows the model was trained on**, not on new animals. Your farm's herd is completely new to the model. When tested fairly on **47 cows the model had never seen**:

- **The real error rate is ~29× higher** (`4.8%` verification error instead of `0.2%`).
- **The vendor's recommended threshold (`0.28`) is unsafe:** if a newly bought cow, calf, or stray unregistered animal walks through the gate, **82 out of 100 passages will be falsely logged under the name of one of your registered cows**, and about **2.6% of your own cows' passages will be logged to the wrong cow**, corrupting milk-yield and veterinary records.
- **Outdoor lighting and 500-cow scale are unverified:** every image in the vendor's dataset came from a single indoor lane between 12:13 PM and 3:05 PM in February–March, and all-black cows fail **~9× more often** than patterned cows.

### 2. What Your Farm Should Expect at Our Safe Setting (`t = 0.64`)
To protect your records, we raised the similarity threshold from `0.28` to **`0.64`** and registered each cow using **5 separate early gate passages**. For a group of **~30–35 registered cows**:

- **~73% of passages** (`69%–77%` across herds) are logged to the **correct cow automatically**.
- **~27% of passages** are flagged as **`"unknown"` for a worker to confirm** (labour cost only, no corrupted records).
- **About 0.5% of registered passages** are logged to the **wrong cow** (`0.45%` on cows not used to choose the threshold; `0.24%` on the cows used).
- **About 6% of passages by unregistered animals** are falsely logged as a herd cow (`6.15%` on cows not used to choose the threshold, `2.97%` on the cows used; up to ~12% depending on the herd). This may exceed the 5% target. The rest (~94%) are caught as `"unknown"`.

**Important warning as your herd grows:** Because every passage is compared against every registered cow, false matches climb steadily with herd size. At `t = 0.64`, unregistered false matches rise from **~5.5% at 50 cows** to **~16% at 150 cows** and **~43% at 500 cows**. Keeping false accepts below 5% in a 100-cow herd needs at least **`t ≈ 0.67`** by our formula, which drops automatic logging to **~64%**; in practice the threshold must be higher, because this estimate has the same optimism as the 0.59 rule.

### 3. Conditions for a Paid Pilot & What Data to Collect Next
Do not sign final acceptance until the vendor or pilot meets four conditions:

1. **4-Week Shadow Pilot (No Live Record Writes):** Run the camera at **`t = 0.64`** (higher for bigger herds: at least `~0.65–0.68` for 50–150 cows) alongside your current logging process. Have staff verify every `"unknown"` alert plus a random **5% sample of automatic logs**; proceed only if wrong-cow logs stay **below 1%** on your actual herd.
2. **Multi-Frame Passage Averaging & Crop Fix:** Require the vendor to average all frames captured during a single gate walk (which raised automatic logging by **+5 percentage points** in our tests). Also try keeping the cow's natural `2.3:1` body aspect ratio instead of squashing to a square, and removing mirror-flip training augmentations *(hypothesis, not tested)*.
3. **Register Every Cow Over 5 Separate Passages:** Never register a cow from a single photo (`k = 1` cuts automatic logging down to `58%`).
4. **Collect Missing Farm Data Before Full Rollout:** Record labelled passages at **your own gate** covering (a) **morning, evening, and artificial night parlour lighting**, (b) **solid-black / low-marking cows**, (c) **seasonal coat changes and mud/moisture**, and (d) **at least 150–200 distinct cows** (with ground-truth ear-tag or RFID logs during collection so zero duplicate or mixed IDs enter the dataset).
