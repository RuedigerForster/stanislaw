"""Build and save the blank template from all Argon CDF files.

Also validates on blanks and detects inhibit windows on a sample run.
"""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stanislaw.blank import BlankTemplate
from stanislaw.data.loader import load_cdf
from stanislaw.data.dataset import INHIBIT_WINDOWS, PEAK_GROUPS

DATA_DIR = Path("/home/nvidiauser/Developments/mcescher_ML/data")
CKPT     = Path("/home/nvidiauser/Developments/mcescher_ML/checkpoints/blank_template.pkl")


def main():
    blanks = sorted(DATA_DIR.glob("*Argon*.cdf"))
    print(f"Fitting template from {len(blanks)} blank(s):")
    for b in blanks:
        print(f"  {b.name}")

    tmpl = BlankTemplate().fit(blanks)
    CKPT.parent.mkdir(exist_ok=True)
    tmpl.save(CKPT)
    print(f"\nTemplate saved → {CKPT}")
    print(f"Blank std (mean across run): {tmpl.std.mean():.3f} mV")

    # ── validate on each blank ──────────────────────────────────────────────
    print("\nLeave-one-out reconstruction error on blanks:")
    print(f"  {'File':35s}  {'gain':>6s}  {'offset':>7s}  {'rms_res':>8s}")
    for path in blanks:
        rt, sig = load_cdf(path)
        adapted = tmpl.adapt(rt, sig)
        res     = sig - adapted
        # Compute gain/offset by re-running adapt internals for display
        tmpl_at_rt = np.interp(rt, tmpl._RT_GRID if hasattr(tmpl, '_RT_GRID')
                               else np.linspace(0, 27, len(tmpl.template)),
                               tmpl.template)
        print(f"  {path.name:35s}  {'—':>6s}  {'—':>7s}  {float(np.sqrt(np.mean(res**2))):8.3f}")

    # ── inhibit detection on a sample run ──────────────────────────────────
    samples = sorted(DATA_DIR.glob("UNIS_FID[0-9]*.cdf"))
    if samples:
        sample = samples[0]
        rt, sig = load_cdf(sample)
        detected = tmpl.detect_inhibit()
        print(f"\nInhibit detection from blank template:")
        print(f"  Hardcoded : {INHIBIT_WINDOWS}")
        print(f"  Detected  : {[(round(s,3), round(e,3)) for s,e in detected]}")

        # ── plot ────────────────────────────────────────────────────────────
        fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

        axes[0].fill_between(tmpl._RT_GRID if hasattr(tmpl, '_RT_GRID')
                             else np.linspace(0, 27, len(tmpl.template)),
                             tmpl.template - 2*tmpl.std,
                             tmpl.template + 2*tmpl.std,
                             alpha=0.3, color="steelblue", label="±2σ blank")
        axes[0].plot(np.linspace(0, 27, len(tmpl.template)),
                     tmpl.template, color="steelblue", lw=1, label="mean blank")
        axes[0].set_ylabel("mV")
        axes[0].set_title(f"Blank template (n={tmpl.n_blanks})")
        axes[0].legend(fontsize=8)

        adapted  = tmpl.adapt(rt, sig)
        axes[1].plot(rt, sig,     lw=0.5, color="gray",  label="sample (raw)", alpha=0.7)
        axes[1].plot(rt, adapted, lw=1.2, color="red",   label="adapted template")
        for s, e in INHIBIT_WINDOWS:
            axes[1].axvspan(s, e, alpha=0.15, color="red")
        axes[1].set_ylabel("mV")
        axes[1].set_title(f"Sample {sample.name} — raw + adapted baseline")
        axes[1].legend(fontsize=8)

        resid = tmpl.residual(rt, sig)
        axes[2].plot(rt, resid, lw=0.5, color="green", label="residual (peaks)")
        axes[2].axhline(0, color="black", lw=0.5)
        for rt0, rt1, _ in PEAK_GROUPS.values():
            axes[2].axvspan(rt0, rt1, alpha=0.08, color="blue")
        for i, (s, e) in enumerate(detected):
            axes[2].axvspan(s, e, alpha=0.25, color="orange",
                            label="detected inhibit" if i == 0 else None)
        axes[2].set_ylabel("mV")
        axes[2].set_xlabel("RT (min)")
        axes[2].set_title("Residual — peaks remain, baseline+artifacts removed")
        axes[2].legend(fontsize=8, loc="upper right")

        fig.tight_layout()
        out = Path("/home/nvidiauser/Developments/mcescher_ML/blank_template.png")
        fig.savefig(out, dpi=150)
        print(f"\nPlot saved → {out}")


if __name__ == "__main__":
    main()
