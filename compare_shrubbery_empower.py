"""Compare classic shrubbery area_cons against Empower areas embedded in CDF files."""

import os
os.environ.setdefault("JAX_PLATFORMS", "cuda")

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from stanislaw.data.loader import load_cdf_dir, read_embedded_peaks, read_mcescher_peaks
from stanislaw.data.dataset import EXCLUDED_FILES

DATA_DIR = Path("/home/nvidiauser/Developments/mcescher_ML/data")
OUT      = Path("/home/nvidiauser/Developments/mcescher_ML/comparison with reference.png")

COMPOUNDS = ["Methane", "Ethane", "Propane", "iso-Butane", "n-Butane"]


def main():
    mcescher = read_mcescher_peaks(DATA_DIR / "mcescher_peaks.csv")

    empower_areas  = {c: [] for c in COMPOUNDS}
    shrubbery_areas = {c: [] for c in COMPOUNDS}

    for cdf_path in sorted(DATA_DIR.glob("UNIS_FID*.cdf")):
        if cdf_path.name in EXCLUDED_FILES:
            continue
        emp_peaks = {name: area for name, rt, area in read_embedded_peaks(cdf_path)}
        shr_peaks = mcescher.get(cdf_path.name, {})
        for compound in COMPOUNDS:
            if compound in emp_peaks and compound in shr_peaks:
                empower_areas[compound].append(emp_peaks[compound])
                shrubbery_areas[compound].append(shr_peaks[compound])

    colors = {"Methane": "tab:blue", "Ethane": "tab:orange", "Propane": "tab:green",
              "iso-Butane": "tab:red", "n-Butane": "tab:purple"}

    fig, ax = plt.subplots(figsize=(8, 7))

    all_emp, all_shr = [], []
    for compound in COMPOUNDS:
        e = np.array(empower_areas[compound])
        s = np.array(shrubbery_areas[compound])
        if len(e) < 3:
            continue
        rel_err_pct = np.abs(s - e) / e * 100
        r, _ = stats.pearsonr(e, s)
        ax.scatter(e, s, s=12, alpha=0.7, color=colors[compound],
                   label=f"{compound} (n={len(e)}, R={r:.5f}, med={np.median(rel_err_pct):.1f}%)")
        all_emp.extend(e.tolist())
        all_shr.extend(s.tolist())
        print(f"{compound:12s}  n={len(e):3d}  R={r:.5f}  "
              f"median|err|={np.median(rel_err_pct):.2f}%  max|err|={rel_err_pct.max():.2f}%")

    all_emp = np.array(all_emp)
    all_shr = np.array(all_shr)
    lo = min(all_emp.min(), all_shr.min())
    hi = max(all_emp.max(), all_shr.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="1:1")

    # 2nd-degree polynomial fit
    coeffs = np.polyfit(all_emp, all_shr, 2)
    p2 = np.poly1d(coeffs)
    x_fit = np.linspace(lo, hi, 500)
    ax.plot(x_fit, p2(x_fit), "r-", lw=1.5,
            label=f"poly2: {coeffs[0]:.3e}x² + {coeffs[1]:.4f}x + {coeffs[2]:.1f}")

    r_all, _ = stats.pearsonr(all_emp, all_shr)
    rel_all = np.abs(all_shr - all_emp) / all_emp * 100
    print(f"\n{'All':12s}  n={len(all_emp):3d}  R={r_all:.5f}  "
          f"median|err|={np.median(rel_all):.2f}%  max|err|={rel_all.max():.2f}%")
    print(f"Poly2 coeffs: a={coeffs[0]:.6e}  b={coeffs[1]:.6f}  c={coeffs[2]:.4f}")

    ax.set_xlabel("Empower area (mVs)")
    ax.set_ylabel("Shrubbery area_cons (mVs)")
    ax.set_title(f"Classic shrubbery vs Empower  —  all compounds  (R={r_all:.5f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"\nPlot saved to {OUT}")


if __name__ == "__main__":
    main()
