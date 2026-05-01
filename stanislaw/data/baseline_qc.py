"""
Batch baseline quality control via PCA with Marchenko-Pastur significance test.

For each run, the signal in inter-peak baseline sections is extracted and
resampled into a fixed-length feature vector.  PCA is applied to the
N × p feature matrix.  Eigenvalues are compared against the Marchenko-Pastur
null distribution to determine how many principal components carry genuine
structure:

  n_significant == 1  →  homogeneous batch, only normal detector drift
  n_significant  > 1  →  systematic baseline perturbation in some runs
                          (contamination, column bleed, flow instability …)

The test is method-independent: no RT windows beyond the peak group
definitions and inhibit windows already known to the pipeline are needed.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from .loader import load_cdf
from .dataset import PEAK_GROUPS, INHIBIT_WINDOWS, EXCLUDED_FILES, fit_baseline


# ---------------------------------------------------------------------------
# Section geometry
# ---------------------------------------------------------------------------

def _baseline_sections(
    rt_max: float,
    peak_groups: dict,
    inhibit_windows: list[tuple[float, float]],
    margin: float = 0.10,
    min_width: float = 0.50,
) -> list[tuple[float, float]]:
    """
    Complement of (peak windows ± margin) ∪ inhibit windows within [0, rt_max].
    Sections narrower than min_width are dropped.
    """
    excluded: list[list[float]] = []
    for lo, hi in inhibit_windows:
        excluded.append([lo, hi])
    for rt_start, rt_end, _ in peak_groups.values():
        excluded.append([rt_start - margin, rt_end + margin])
    excluded.sort()

    merged: list[list[float]] = []
    for lo, hi in excluded:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    sections: list[tuple[float, float]] = []
    cursor = 0.0
    for lo, hi in merged:
        if lo > cursor + min_width:
            sections.append((cursor, lo))
        cursor = hi
    if cursor + min_width < rt_max:
        sections.append((cursor, rt_max))

    return [(lo, hi) for lo, hi in sections if (hi - lo) >= min_width]


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _extract_features(
    rt: np.ndarray,
    signal: np.ndarray,
    sections: list[tuple[float, float]],
    n_pts_per_min: float,
) -> np.ndarray:
    """Resample signal in each section and concatenate into one feature vector."""
    parts: list[np.ndarray] = []
    for lo, hi in sections:
        n = max(5, round((hi - lo) * n_pts_per_min))
        mask = (rt >= lo) & (rt <= hi)
        if mask.sum() < 5:
            continue
        x_old = np.linspace(0.0, 1.0, int(mask.sum()))
        x_new = np.linspace(0.0, 1.0, n)
        parts.append(np.interp(x_new, x_old, signal[mask]).astype(np.float32))
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)


# ---------------------------------------------------------------------------
# Marchenko-Pastur bound
# ---------------------------------------------------------------------------

def _mp_bound(n_samples: int, n_features: int, sigma2: float) -> float:
    """
    Upper edge of the Marchenko-Pastur null distribution.

    Eigenvalues of the sample covariance of a pure-noise N×p matrix
    (i.i.d. N(0, sigma2) entries) fall below this bound with high probability.
    sigma2 is estimated as the median eigenvalue (robust to a few large
    signal PCs inflating the mean).
    """
    q = n_features / n_samples
    return sigma2 * (1.0 + np.sqrt(q)) ** 2


# ---------------------------------------------------------------------------
# Main QC function
# ---------------------------------------------------------------------------

def baseline_pca_qc(
    cdf_dir: str | Path,
    peak_groups: dict | None = None,
    inhibit_windows: list | None = None,
    pattern: str = "*.cdf",
    n_pts_per_min: float = 10.0,
    apply_baseline_correction: bool = False,
) -> dict:
    """
    Batch baseline QC: PCA + Marchenko-Pastur significance test.

    Analyses inter-peak baseline sections across all matching CDF files and
    reports how many principal components carry genuine structure.  The result
    is purely informational — no files are excluded or flagged as invalid.
    Use the score plot and outlier list to decide which files merit closer
    inspection before committing to a training run.

    Parameters
    ----------
    cdf_dir                  : directory containing CDF files.
    peak_groups              : peak window dict (default: dataset.PEAK_GROUPS).
    inhibit_windows          : inhibit intervals (default: dataset.INHIBIT_WINDOWS).
    pattern                  : glob pattern for CDF files.
    n_pts_per_min            : resampling density for baseline feature vector.
    apply_baseline_correction: subtract fit_baseline() before feature extraction.
                               False (default) characterises the raw baseline shape.

    Returns
    -------
    dict:
        n_significant  int          PCs above the Marchenko-Pastur bound
        eigenvalues    (n_comp,)    sample variances, descending
        mp_bound       float        Marchenko-Pastur upper bound
        scores         (N, n_comp)  PC scores
        loadings       (n_comp, p)  PC loadings (row = PC)
        sections       list         baseline sections used
        filenames      list[str]    one per row of scores
        X              (N, p)       mean-centred feature matrix
    """
    if peak_groups     is None: peak_groups     = PEAK_GROUPS
    if inhibit_windows is None: inhibit_windows = INHIBIT_WINDOWS

    cdf_dir   = Path(cdf_dir)
    cdf_files = sorted(cdf_dir.glob(pattern))
    if not cdf_files:
        raise RuntimeError(f"No CDF files found in {cdf_dir}")

    rt0, _ = load_cdf(cdf_files[0])
    sections = _baseline_sections(float(rt0[-1]), peak_groups, inhibit_windows)
    if not sections:
        raise RuntimeError("No baseline sections derived — check peak_groups / inhibit_windows")

    rows, filenames = [], []
    for path in cdf_files:
        rt, sig = load_cdf(path)
        if apply_baseline_correction:
            sig = sig - fit_baseline(rt, sig)
        vec = _extract_features(rt, sig, sections, n_pts_per_min)
        if vec.size == 0:
            continue
        rows.append(vec)
        filenames.append(path.name)

    # Trim to common length (guard against minor RT-range variation)
    p = min(v.shape[0] for v in rows)
    X_raw = np.stack([v[:p] for v in rows])          # (N, p)
    N = X_raw.shape[0]

    # Mean-centre per feature
    X = X_raw - X_raw.mean(axis=0)

    # PCA via SVD
    n_comp = min(N, p)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    eigenvalues = (s ** 2) / (N - 1)                  # sample variances
    scores      = U * s                                # (N, n_comp)

    # Marchenko-Pastur bound
    sigma2   = float(np.median(eigenvalues))
    mp       = _mp_bound(N, p, sigma2)
    n_sig    = int((eigenvalues > mp).sum())

    return dict(
        n_significant = n_sig,
        eigenvalues   = eigenvalues,
        mp_bound      = mp,
        scores        = scores,
        loadings      = Vt,
        sections      = sections,
        filenames     = filenames,
        X             = X,
    )


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------

def print_baseline_qc_report(result: dict, outlier_sd: float = 3.0) -> None:
    """
    Print a concise baseline QC summary to stdout.  No files are excluded.
    """
    eigs    = result["eigenvalues"]
    mp      = result["mp_bound"]
    scores  = result["scores"]
    files   = result["filenames"]
    n_sig   = result["n_significant"]
    secs    = result["sections"]
    N, p    = result["X"].shape

    total_var = float(eigs.sum())
    pct = lambda e: 100.0 * e / total_var

    print(f"\nBaseline PCA QC  —  {N} runs  |  {p} features  |  "
          f"{len(secs)} baseline sections")
    print(f"  Marchenko-Pastur bound : {mp:.4f}")
    print(f"  Significant PCs        : {n_sig}")
    print(f"  PC1 variance           : {pct(eigs[0]):.1f}%")
    if len(eigs) > 1:
        print(f"  PC2 variance           : {pct(eigs[1]):.1f}%")
    if len(eigs) > 2:
        print(f"  PC3 variance           : {pct(eigs[2]):.1f}%")

    # Outliers on each of the first 3 PCs
    for pc_idx in range(min(3, scores.shape[1])):
        col = scores[:, pc_idx]
        med, sd = float(np.median(col)), float(np.std(col))
        outliers = [(files[i], col[i]) for i in range(N)
                    if abs(col[i] - med) > outlier_sd * sd]
        if outliers:
            print(f"\n  PC{pc_idx+1} outliers (>{outlier_sd:.0f}σ):")
            for fname, score in sorted(outliers, key=lambda t: abs(t[1]), reverse=True):
                print(f"    {fname}  (score {score:+.1f})")

    print()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_baseline_qc(
    result: dict,
    max_eigenvalues: int = 20,
    label_outliers: bool = True,
    outlier_sd: float = 3.0,
) -> plt.Figure:
    """
    Two-panel figure: scree plot with MP bound, and PC1 vs PC2 score plot.

    Runs whose PC2 score deviates more than outlier_sd × σ from the median
    are labelled in the score plot.
    """
    eigs     = result["eigenvalues"]
    mp       = result["mp_bound"]
    scores   = result["scores"]
    files    = result["filenames"]
    n_sig    = result["n_significant"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Baseline PCA QC  —  {len(files)} runs  |  "
        f"{n_sig} significant PC{'s' if n_sig != 1 else ''}",
        fontsize=12, fontweight="bold"
    )

    # --- Scree plot ---
    ax = axes[0]
    k  = min(max_eigenvalues, len(eigs))
    idx = np.arange(1, k + 1)
    colors = ["steelblue" if e > mp else "lightsteelblue" for e in eigs[:k]]
    ax.bar(idx, eigs[:k], color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(mp, color="firebrick", lw=1.5, ls="--",
               label=f"Marchenko-Pastur bound ({mp:.3f})")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Eigenvalue (sample variance)")
    ax.set_title("Scree plot")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend(fontsize=9)

    # --- Score plot PC1 vs PC2 ---
    ax = axes[1]
    pc1 = scores[:, 0]
    pc2 = scores[:, 1] if scores.shape[1] > 1 else np.zeros(len(files))

    ax.scatter(pc1, pc2, c="steelblue", s=30, alpha=0.7, zorder=3)
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.axvline(0, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("Score plot  (PC1 vs PC2)")

    if label_outliers and scores.shape[1] > 1:
        med2  = float(np.median(pc2))
        sd2   = float(np.std(pc2))
        thresh = outlier_sd * sd2
        for i, fname in enumerate(files):
            if abs(pc2[i] - med2) > thresh:
                ax.annotate(fname.replace(".cdf", ""),
                            (pc1[i], pc2[i]),
                            fontsize=7, xytext=(4, 4),
                            textcoords="offset points")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Single-sample QC against blank template
# ---------------------------------------------------------------------------

def baseline_zscore_qc(
    rt: np.ndarray,
    signal: np.ndarray,
    template,                          # BlankTemplate instance
    threshold: float = 3.0,
    peak_groups: dict | None = None,
    inhibit_windows: list | None = None,
) -> dict:
    """
    Single-sample baseline quality control against a trained blank template.

    For each point in the inter-peak baseline sections, computes the z-score:

        z = (sample_signal − blank_mean) / blank_std

    Points where |z| > threshold are flagged.  Contiguous flagged regions are
    merged into windows and returned alongside summary statistics.

    Parameters
    ----------
    rt, signal       : sample chromatogram arrays.
    template         : fitted BlankTemplate (provides mean and std).
    threshold        : z-score threshold for flagging (default 3.0).
    peak_groups      : override default PEAK_GROUPS.
    inhibit_windows  : override default INHIBIT_WINDOWS.

    Returns
    -------
    dict:
        z_rt          (M,)  RT values of baseline points evaluated
        z_scores      (M,)  z-scores at those points
        flagged       list of (rt_start, rt_end) windows where |z| > threshold
        max_z         float  maximum |z| observed
        n_flagged     int    number of baseline points above threshold
        sections      list   baseline sections used
    """
    if peak_groups     is None: peak_groups     = PEAK_GROUPS
    if inhibit_windows is None: inhibit_windows = INHIBIT_WINDOWS

    sections = _baseline_sections(float(rt[-1]), peak_groups, inhibit_windows)

    tmpl_mean = np.interp(rt, template._RT_GRID if hasattr(template, "_RT_GRID")
                          else np.linspace(0.0, 27.0, len(template.template)),
                          template.template.astype(np.float64))
    tmpl_std  = np.interp(rt, template._RT_GRID if hasattr(template, "_RT_GRID")
                          else np.linspace(0.0, 27.0, len(template.std)),
                          template.std.astype(np.float64))
    noise_floor = float(tmpl_std.mean()) + 1e-6

    z_rt_list, z_val_list = [], []
    for lo, hi in sections:
        mask = (rt >= lo) & (rt <= min(hi, rt[-1]))
        if mask.sum() < 4:
            continue
        denom = np.where(tmpl_std[mask] > noise_floor * 0.1,
                         tmpl_std[mask], noise_floor)
        z = (signal[mask].astype(np.float64) - tmpl_mean[mask]) / denom
        z_rt_list.append(rt[mask])
        z_val_list.append(z)

    if not z_rt_list:
        return dict(z_rt=np.empty(0), z_scores=np.empty(0),
                    flagged=[], max_z=0.0, n_flagged=0, sections=sections)

    z_rt     = np.concatenate(z_rt_list)
    z_scores = np.concatenate(z_val_list)

    # Merge contiguous flagged points into windows
    above = np.abs(z_scores) > threshold
    flagged: list[tuple[float, float]] = []
    in_win, t_start = False, 0.0
    for i, flag in enumerate(above):
        if flag and not in_win:
            t_start, in_win = float(z_rt[i]), True
        elif not flag and in_win:
            flagged.append((t_start, float(z_rt[i])))
            in_win = False
    if in_win:
        flagged.append((t_start, float(z_rt[-1])))

    return dict(
        z_rt      = z_rt,
        z_scores  = z_scores,
        flagged   = flagged,
        max_z     = float(np.abs(z_scores).max()),
        n_flagged = int(above.sum()),
        sections  = sections,
    )


def plot_baseline_zscore_qc(
    rt: np.ndarray,
    signal: np.ndarray,
    result: dict,
    threshold: float = 3.0,
) -> plt.Figure:
    """
    Two-panel figure: sample signal with flagged baseline regions overlaid,
    and z-score trace with threshold lines.
    """
    z_rt     = result["z_rt"]
    z_scores = result["z_scores"]
    flagged  = result["flagged"]
    max_z    = result["max_z"]

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=False)
    fig.suptitle(
        f"Baseline z-score QC  —  max |z| = {max_z:.1f}  |  "
        f"{len(flagged)} flagged region{'s' if len(flagged) != 1 else ''}",
        fontsize=12, fontweight="bold",
    )

    # --- Top: raw signal with flagged windows ---
    ax = axes[0]
    ax.plot(rt, signal, lw=0.8, color="steelblue")
    for lo, hi in flagged:
        ax.axvspan(lo, hi, color="firebrick", alpha=0.25)
    ax.set_ylabel("Signal (mV)")
    ax.set_title("Sample chromatogram  (flagged baseline regions in red)")

    # --- Bottom: z-score trace ---
    ax = axes[1]
    ax.plot(z_rt, z_scores, lw=0.8, color="steelblue")
    ax.axhline( threshold, color="firebrick", lw=1.2, ls="--", label=f"+{threshold}σ")
    ax.axhline(-threshold, color="firebrick", lw=1.2, ls="--", label=f"−{threshold}σ")
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("Retention time (min)")
    ax.set_ylabel("z-score")
    ax.set_title("Baseline z-score vs blank template")
    ax.legend(fontsize=9)

    fig.tight_layout()
    return fig
