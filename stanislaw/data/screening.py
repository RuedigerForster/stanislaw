"""
Automated screening of CDF files for training set quality control.

Three independent checks are combined into a single pass:

  1. PCA batch outlier (no blank needed)
     Runs baseline_pca_qc on the full directory; files whose score on any of
     the first 3 PCs deviates more than outlier_sd × σ from the batch median
     are flagged.  Catches baseline shape anomalies, contamination, and
     systematic drift outliers.

  2. Blank z-score (requires a fitted BlankTemplate)
     For each file, compares the baseline sections against the blank template
     mean ± std.  Files where max |z| > zscore_threshold or where more than
     zscore_frac_threshold of baseline points are flagged are excluded.
     Catches artifact spikes in baseline anchor regions.

  3. Near-zero peak-window amplitude
     For each peak group, computes the window amplitude (max − min of the
     baseline-corrected window).  Files whose amplitude falls below
     min_amplitude_mV are flagged as pathological (near-zero or flat signal
     where a peak is expected).

Returns a dict {filename: [reason, ...]} for all flagged files.
The set of flagged filenames is the union across all three checks.
"""

from __future__ import annotations
from pathlib import Path

import numpy as np

from .loader import load_cdf
from .dataset import (PEAK_GROUPS, INHIBIT_WINDOWS, EXCLUDED_FILES,
                      fit_baseline, _extract_window)
from .baseline_qc import baseline_pca_qc, baseline_zscore_qc


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def screen_training_files(
    cdf_dir: str | Path,
    pattern: str = "*.cdf",
    *,
    template=None,
    outlier_sd: float = 3.0,
    zscore_threshold: float = 5.0,
    zscore_frac_threshold: float = 0.05,
    min_amplitude_mV: float = 0.5,
    peak_groups: dict | None = None,
    inhibit_windows: list | None = None,
    skip_files: set[str] | None = None,
) -> dict[str, list[str]]:
    """
    Screen all CDF files in cdf_dir and return flagged filenames with reasons.

    Parameters
    ----------
    cdf_dir              : directory containing CDF files.
    pattern              : glob pattern (default ``*.cdf``).
    template             : fitted BlankTemplate for z-score check; skipped if None.
    outlier_sd           : PCA score threshold in σ units (default 3.0).
    zscore_threshold     : max |z| threshold for blank z-score check (default 5.0).
    zscore_frac_threshold: fraction of baseline points allowed above threshold
                           before the file is flagged (default 0.05 = 5 %).
    min_amplitude_mV     : minimum peak-window amplitude; below this the file is
                           flagged as pathological (default 0.5 mV).
    peak_groups          : override default PEAK_GROUPS.
    inhibit_windows      : override default INHIBIT_WINDOWS.
    skip_files           : filenames to skip entirely (e.g. blank runs).

    Returns
    -------
    dict mapping filename → list of reason strings.
    An empty dict means no files were flagged.
    """
    if peak_groups     is None: peak_groups     = PEAK_GROUPS
    if inhibit_windows is None: inhibit_windows = INHIBIT_WINDOWS
    if skip_files      is None: skip_files      = set()

    cdf_dir   = Path(cdf_dir)
    cdf_files = sorted(cdf_dir.glob(pattern))
    candidate_files = [f for f in cdf_files if f.name not in skip_files]

    flagged: dict[str, list[str]] = {}

    def _flag(name: str, reason: str) -> None:
        flagged.setdefault(name, []).append(reason)

    # ------------------------------------------------------------------
    # Check 1: PCA batch outlier
    # ------------------------------------------------------------------
    try:
        pca = baseline_pca_qc(cdf_dir, peak_groups=peak_groups,
                               inhibit_windows=inhibit_windows, pattern=pattern)
        scores    = pca["scores"]
        filenames = pca["filenames"]
        n_pcs     = min(3, scores.shape[1])

        for pc_idx in range(n_pcs):
            col = scores[:, pc_idx]
            med = float(np.median(col))
            sd  = float(np.std(col))
            if sd < 1e-9:
                continue
            for i, fname in enumerate(filenames):
                if fname in skip_files:
                    continue
                if abs(col[i] - med) > outlier_sd * sd:
                    _flag(fname,
                          f"PCA PC{pc_idx + 1} outlier "
                          f"(score {col[i]:+.1f}, threshold ±{outlier_sd * sd:.1f})")
    except Exception as exc:
        print(f"[screening] PCA check skipped: {exc}")

    # ------------------------------------------------------------------
    # Check 2: Blank z-score per file
    # ------------------------------------------------------------------
    if template is not None:
        for path in candidate_files:
            try:
                rt, signal = load_cdf(path)
                result = baseline_zscore_qc(rt, signal, template,
                                            threshold=zscore_threshold,
                                            peak_groups=peak_groups,
                                            inhibit_windows=inhibit_windows)
                n_total   = len(result["z_scores"])
                n_flagged = result["n_flagged"]
                max_z     = result["max_z"]
                frac      = n_flagged / n_total if n_total > 0 else 0.0

                if max_z > zscore_threshold and frac > zscore_frac_threshold:
                    _flag(path.name,
                          f"Blank z-score: max |z| = {max_z:.1f}, "
                          f"{n_flagged}/{n_total} baseline points flagged "
                          f"({100 * frac:.1f} %)")
            except Exception as exc:
                print(f"[screening] z-score check failed for {path.name}: {exc}")

    # ------------------------------------------------------------------
    # Check 3: Near-zero amplitude in peak windows
    # ------------------------------------------------------------------
    for path in candidate_files:
        try:
            rt, signal = load_cdf(path)
            signal_bc  = signal - fit_baseline(rt, signal)
            for group_name, (rt_start, rt_end, _) in peak_groups.items():
                result = _extract_window(rt, signal_bc, rt_start, rt_end)
                if result is None:
                    continue
                _, amplitude, _ = result
                if amplitude < min_amplitude_mV:
                    _flag(path.name,
                          f"Near-zero amplitude in '{group_name}' window "
                          f"({amplitude:.3f} mV < {min_amplitude_mV} mV)")
        except Exception as exc:
            print(f"[screening] amplitude check failed for {path.name}: {exc}")

    return flagged


def report_screening(flagged: dict[str, list[str]]) -> None:
    """Print a concise screening report to stdout."""
    if not flagged:
        print("Screening: no files flagged.")
        return

    print(f"\nScreening report  —  {len(flagged)} file(s) flagged:\n")
    for fname in sorted(flagged):
        print(f"  {fname}")
        for reason in flagged[fname]:
            print(f"    • {reason}")
    print()


def excluded_from_screening(
    flagged: dict[str, list[str]],
    also_exclude: set[str] | None = None,
) -> set[str]:
    """
    Return the union of screened files and the static EXCLUDED_FILES set.

    Pass the result as the ``excluded`` argument to build_group_dataset
    (after adding that parameter there) or use it for manual review.
    """
    result = set(EXCLUDED_FILES) | set(flagged.keys())
    if also_exclude:
        result |= also_exclude
    return result
