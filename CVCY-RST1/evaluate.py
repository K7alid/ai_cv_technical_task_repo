"""Score restored images against the clean images: PSNR, SSIM, LPIPS, DISTS, with 95% bootstrap intervals.

python evaluate.py --gt data/val/clean --systems identity=data/val/degraded ours=val_outputs --out results.csv
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
import lpips
from PIL import Image
from tqdm import tqdm
from skimage.metrics import structural_similarity


def load_dists():
    # DISTS_pytorch looks for weights.pt under sys.prefix, which is wrong on Colab: point it to the real file
    import importlib.metadata as md
    from DISTS_pytorch import DISTS
    path = next((str(f.locate()) for f in md.files("DISTS-pytorch") or [] if f.name == "weights.pt"), None)
    if path is None:
        return DISTS()
    old, sys.prefix = sys.prefix, os.path.dirname(path)
    try:
        return DISTS()
    finally:
        sys.prefix = old


def psnr(p, g):
    return 10 * np.log10(255.0 ** 2 / np.mean((p.astype(np.float64) - g.astype(np.float64)) ** 2))


def ssim(p, g):  # Wang et al. 2004 settings, per RGB channel, averaged
    return structural_similarity(g, p, channel_axis=2, data_range=255, gaussian_weights=True,
                                 sigma=1.5, use_sample_covariance=False)


def bootstrap_ci(x, n_boot=10000, seed=0):
    """Mean and 95% percentile bootstrap interval over images."""
    x = np.asarray(x)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    lo, hi = np.quantile(x[idx].mean(1), [0.025, 0.975])
    return x.mean(), lo, hi


ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True)
ap.add_argument("--systems", nargs="+", required=True, help="name=folder pairs")
ap.add_argument("--out", default="results.csv")
args = ap.parse_args()

lp = lpips.LPIPS(net="alex", version="0.1", verbose=False).cuda().eval()
dists = load_dists().cuda().eval()
to_t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float().div(255).cuda()   # [0, 1]

names = sorted(f for f in os.listdir(args.gt) if f.endswith(".png"))
os.makedirs("results", exist_ok=True)
rows = []
for spec in args.systems:
    system, folder = spec.split("=")
    per_image = []
    for n in tqdm(names, desc=system):
        p = np.asarray(Image.open(os.path.join(folder, n)).convert("RGB"))
        g = np.asarray(Image.open(os.path.join(args.gt, n)).convert("RGB"))
        with torch.no_grad():
            P, G = to_t(p), to_t(g)
            per_image.append(dict(image=n, psnr=psnr(p, g), ssim=ssim(p, g),
                                  lpips=lp(P * 2 - 1, G * 2 - 1).item(),   # LPIPS wants [-1, 1]
                                  dists=dists(P, G).item()))
    df = pd.DataFrame(per_image)
    df.to_csv(f"results/per_image_{system}.csv", index=False)
    row = dict(system=system, n=len(df))
    for m in ["psnr", "ssim", "lpips", "dists"]:
        row[m], row[f"{m}_lo"], row[f"{m}_hi"] = bootstrap_ci(df[m])
    rows.append(row)

res = pd.DataFrame(rows).round(4)
res.to_csv(args.out, index=False)
print(res[["system", "n", "psnr", "psnr_lo", "psnr_hi", "ssim", "lpips", "dists"]].to_string(index=False))
