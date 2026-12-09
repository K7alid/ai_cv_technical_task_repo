"""Declared post-processing: wavelet colour fix (as in StableSR).

The output's lowest-frequency band (global colour / brightness) is replaced by the degraded input's.
The degradation keeps these very low frequencies almost intact, while the VAE path can drift in colour.
No learned component, no extra model.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

KERNEL = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32) / 16.0


def low_band(x, levels=5):
    """5-level a-trous blur (dilations 1, 2, 4, 8, 16): keeps only the lowest frequencies."""
    k = KERNEL.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    for i in range(levels):
        d = 2 ** i
        x = F.conv2d(F.pad(x, (d, d, d, d), mode="replicate"), k, groups=3, dilation=d)
    return x


def to_tensor(img):
    return torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def postprocess(output, degraded, mode="wavelet"):
    if mode == "none":
        return output
    o, d = to_tensor(output), to_tensor(degraded)
    y = (o - low_band(o) + low_band(d)).clamp(0, 1)          # output detail + input colour
    return Image.fromarray((y[0].permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8))
