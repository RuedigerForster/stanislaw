"""Inspect Propane detection window, baseline, and Empower vs shrubbery areas."""

import os
os.environ.setdefault("JAX_PLATFORMS", "cuda")

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stanislaw.data.loader import load_cdf, read_embedded_peaks, read_mcescher_peaks
from stanislaw.data.dataset import fit_baseline, EXCLUDED_FILES, PEAK_GROUPS

DATA_DIR = Path("/home/nvidiauser/Developments/mcescher_ML/data")
OUT      = Path("/home/nvidiauser/Developments/mcescher_ML/propane_window.png")

RT_PLOT = (2.8, 5.5)   # zoom into the pre-Propane baseline anchor region
WIN_START, WIN_END = PEAK_GROUPS["Propane"][:2]

mcescher = read_mcescher_peaks(DATA_DIR / "mcescher_peaks.csv")


def pick_representative(n=6):
    """Pick n files spread across the Propane area range."""
    candidates = []
    for cdf_path in sorted(DATA_DIR.glob("UNIS_FID*.cdf")):
        if cdf_path.name in EXCLUDED_FILES:
            continue
        shr = mcescher.get(cdf_path.name, {}).get("Propane")
        emp_peaks = {name: area for name, rt, area in read_embedded_peaks(cdf_path)}
        emp = emp_peaks.get("Propane")
        if shr and emp:
            candidates.append((shr, emp, cdf_path))
    candidates.sort(key=lambda t: t[0])
    step = max(1, len(candidates) // n)
    return candidates[::step][:n]


def main():
    runs = pick_representative(6)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=False)
    axes = axes.flatten()

    for ax, (shr, emp, cdf_path) in zip(axes, runs):
        rt, signal = load_cdf(cdf_path)
        baseline   = fit_baseline(rt, signal)
        corrected  = signal - baseline

        mask = (rt >= RT_PLOT[0]) & (rt <= RT_PLOT[1])
        rt_s, sig_s, bas_s, cor_s = rt[mask], signal[mask], baseline[mask], corrected[mask]

        ax.plot(rt_s, sig_s,   lw=0.8, color="steelblue", label="raw")
        ax.plot(rt_s, bas_s,   lw=1.2, color="red",       label="baseline")
        ax.plot(rt_s, cor_s,   lw=0.8, color="green",     label="corrected", alpha=0.7)
        ax.axvspan(WIN_START, WIN_END, alpha=0.08, color="orange", label="window")
        ax.axvline(WIN_START, color="orange", lw=0.8, ls="--")
        ax.axvline(WIN_END,   color="orange", lw=0.8, ls="--")
        ax.axhline(0, color="black", lw=0.4)

        rel_err = (shr - emp) / emp * 100
        ax.set_title(f"{cdf_path.name}\nEmpower={emp:.0f}  Shrub={shr:.0f}  err={rel_err:+.1f}%",
                     fontsize=8)
        ax.set_xlabel("RT (min)", fontsize=8)
        ax.set_ylabel("mV", fontsize=8)
        ax.legend(fontsize=6)

    fig.suptitle(f"Propane window [{WIN_START}–{WIN_END} min] — raw / baseline / corrected", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {OUT}")


if __name__ == "__main__":
    main()
