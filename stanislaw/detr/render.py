"""Render a chromatogram ROI as JPEG with recorded axis limits.

The xlim is saved alongside the image so that normalised DETR bbox coordinates
[cx, cy, w, h] ∈ [0,1] can be mapped back to RT without any pixel geometry.
"""

import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def render_roi(
    rt: np.ndarray,
    signal: np.ndarray,
    center_rt: float,
    half_min: float = 1.5,
    img_size: tuple[int, int] = (400, 300),
) -> tuple[Image.Image, tuple[float, float]]:
    """
    Render the signal window [center_rt ± half_min] as an RGB PIL image.

    Returns
    -------
    img    : PIL.Image (RGB)
    xlim   : (rt_left, rt_right) — the exact x-axis limits used
    """
    lo, hi = center_rt - half_min, center_rt + half_min
    mask = (rt >= lo) & (rt <= hi)
    rt_seg = rt[mask]
    sig_seg = signal[mask]

    fig, ax = plt.subplots(figsize=(img_size[0] / 100, img_size[1] / 100), dpi=100)
    ax.plot(rt_seg, sig_seg, color="black", linewidth=1.0)
    ax.set_xlim(lo, hi)
    ax.axis("off")
    fig.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    return img, (lo, hi)


def bbox_to_rt(cx: float, cy: float, w: float, h: float,
               xlim: tuple[float, float]) -> tuple[float, float]:
    """
    Map a normalised DETR bbox [cx, cy, w, h] ∈ [0,1] to RT boundaries.

    Uses only the recorded xlim — no pixel geometry constants.
    """
    rt_span = xlim[1] - xlim[0]
    rt_left  = xlim[0] + (cx - w / 2.0) * rt_span
    rt_right = xlim[0] + (cx + w / 2.0) * rt_span
    return rt_left, rt_right
