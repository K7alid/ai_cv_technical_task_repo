"""Paired comparisons (ours vs each other system on the SAME images) and the seed spread.

python paired.py            # reads results/per_image_*.csv and results_seeds.csv, writes results_paired.csv
Same code as train.ipynb Cell 18, as a script so it runs on a CPU in a second.
"""
import numpy as np
import pandas as pd


def paired(a, b, metric, n_boot=10000):
    """Mean of (a - b) on the same images, with a 95% bootstrap interval.
    If the interval does not contain 0, the difference is not luck.
    a_wins = share of images where a's value is LARGER (for LPIPS / DISTS larger is worse)."""
    d = (pd.read_csv(f"results/per_image_{a}.csv")[metric].values
         - pd.read_csv(f"results/per_image_{b}.csv")[metric].values)
    idx = np.random.default_rng(0).integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
    return dict(a=a, b=b, metric=metric, diff=d.mean(), lo=lo, hi=hi, a_wins=(d > 0).mean())


rows = [paired("ours", b, m) for b in ["identity", "classical", "zeroshot", "ours_no_post"]
        for m in ["psnr", "ssim", "lpips", "dists"]]
paired_df = pd.DataFrame(rows).round(4)
paired_df.to_csv("results_paired.csv", index=False)
print(paired_df.to_string(index=False))

seeds = pd.read_csv("results_seeds.csv")
print("\nseed spread (5 inference seeds):")
print(seeds[["psnr", "ssim", "lpips", "dists"]].agg(["mean", "std"]).round(4))
