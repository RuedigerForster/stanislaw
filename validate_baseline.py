"""Validate per-run baseline correction on the Argon blank.

Expected result:
  - corrected signal is ~zero everywhere (no phantom peaks)
  - residual RMS in reverse windows < noise floor of raw signal
  - no negative excursions larger than noise in peak windows
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stanislaw.data.loader import load_cdf
from stanislaw.data.dataset import fit_baseline, _BASELINE_SECTIONS, INHIBIT_WINDOWS, PEAK_GROUPS

BLANK = Path("/home/nvidiauser/Developments/mcescher_ML/data/UNIS_Argon1085586.cdf")
OUT   = Path("/home/nvidiauser/Developments/mcescher_ML/baseline_validation.png")


def main():
    rt, signal = load_cdf(BLANK)
    baseline   = fit_baseline(rt, signal)
    corrected  = signal - baseline

    # ── metrics ──────────────────────────────────────────────────────────────
    print(f"Raw signal       mean={signal.mean():.2f}  std={signal.std():.2f}")
    print(f"Baseline fit     mean={baseline.mean():.2f}  std={baseline.std():.2f}")
    print()
    print("Baseline section residuals (corrected signal in valid sections):")
    labels = ["post-inh1↔MeEt", "MeEt↔Propane", "Propane↔Butanes",
              "Butanes↔inh2", "inh2↔inh3", "post-inh3"]
    for label, (w0, w1) in zip(labels, _BASELINE_SECTIONS):
        mask = (rt >= w0) & (rt <= min(w1, rt[-1]))
        res  = corrected[mask]
        print(f"  {label:26s}  rms={np.sqrt(np.mean(res**2)):.3f}  "
              f"max|err|={np.abs(res).max():.3f}")

    print()
    print("Peak window corrected signal (should be ~zero for a blank):")
    for group, (rt0, rt1, peaks) in PEAK_GROUPS.items():
        mask = (rt >= rt0) & (rt <= rt1)
        seg  = corrected[mask]
        print(f"  {group:16s} [{rt0}–{rt1}]  "
              f"max={seg.max():.3f}  min={seg.min():.3f}  rms={np.sqrt(np.mean(seg**2)):.3f}")

    # ── plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    axes[0].plot(rt, signal,   lw=0.6, label="raw")
    axes[0].plot(rt, baseline, lw=1.2, label="baseline fit", color="red")
    axes[0].set_ylabel("mV")
    axes[0].set_title("Argon blank — raw signal and baseline fit")
    axes[0].legend()

    axes[1].plot(rt, corrected, lw=0.6, color="green", label="corrected")
    axes[1].axhline(0, color="black", lw=0.5)
    for rt0, rt1, _ in PEAK_GROUPS.values():
        axes[1].axvspan(rt0, rt1, alpha=0.08, color="blue")
    axes[1].set_ylabel("mV")
    axes[1].set_xlabel("RT (min)")
    axes[1].set_title("Corrected signal (should be flat noise; blue bands = peak windows)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"\nPlot saved to {OUT}")


if __name__ == "__main__":
    main()
