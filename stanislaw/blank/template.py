"""Blank template baseline estimator.

Builds a mean blank signal from Argon blank CDF files. For each sample run,
adapts the template (gain + offset, fitted in the valid baseline sections)
and returns the adapted template as the baseline estimate. The residual
(signal − adapted template) isolates peaks and is used as CNN input.

The template also provides automatic inhibit window detection: regions where
the signal deviates from the blank by more than threshold_sigma × blank_std
are flagged as artifacts.
"""

from __future__ import annotations
from pathlib import Path
import pickle
import numpy as np
from scipy.signal import savgol_filter

from ..data.loader import load_cdf
from ..data.dataset import _BASELINE_SECTIONS

# Standard RT grid shared by all blanks and sample runs (27 min at 20 Hz)
_RT_GRID = np.linspace(0.0, 27.0, int(27.0 * 60 * 20))


class BlankTemplate:
    """
    Mean blank signal with per-run gain+offset adaptation.

    Usage
    -----
    tmpl = BlankTemplate().fit(list_of_blank_cdf_paths)
    tmpl.save("checkpoints/blank_template.pkl")

    # At inference:
    tmpl = BlankTemplate.load("checkpoints/blank_template.pkl")
    baseline  = tmpl.adapt(rt, signal)        # estimated baseline
    peak_signal = tmpl.residual(rt, signal)   # baseline-subtracted
    inhibits  = tmpl.detect_inhibit(rt, signal)  # [(start_min, end_min), ...]
    """

    def __init__(self) -> None:
        self.template: np.ndarray | None = None   # (N_GRID,) mean blank
        self.std:      np.ndarray | None = None   # (N_GRID,) blank std
        self.n_blanks: int = 0

    # ------------------------------------------------------------------ fit

    def fit(self, cdf_paths: list[Path | str]) -> "BlankTemplate":
        """Build mean + std template from blank CDF files."""
        signals = []
        for path in cdf_paths:
            rt, sig = load_cdf(path)
            resampled = np.interp(_RT_GRID, rt, sig.astype(np.float64))
            signals.append(resampled)
        stack = np.stack(signals)                  # (n_blanks, N_GRID)
        self.template  = stack.mean(axis=0).astype(np.float32)
        self.std       = stack.std(axis=0).astype(np.float32)
        self.n_blanks  = len(signals)
        return self

    # --------------------------------------------------------- per-run adapt

    def adapt(self, rt: np.ndarray, signal: np.ndarray) -> np.ndarray:
        """
        Fit gain + offset to align template with the valid baseline sections
        of the given run. Returns the adapted template evaluated at rt.
        """
        if self.template is None:
            raise RuntimeError("Call fit() or load() first.")

        tmpl = np.interp(rt, _RT_GRID, self.template)

        t_vals, s_vals = [], []
        for w_start, w_end in _BASELINE_SECTIONS:
            mask = (rt >= w_start) & (rt <= min(w_end, rt[-1]))
            if mask.sum() < 8:
                continue
            t_vals.append(tmpl[mask])
            s_vals.append(signal[mask])

        if not t_vals:
            return tmpl.astype(np.float32)

        t_cat = np.concatenate(t_vals)
        s_cat = np.concatenate(s_vals)

        # Least-squares: signal ≈ a × template + b
        A = np.column_stack([t_cat, np.ones_like(t_cat)])
        (a, b), *_ = np.linalg.lstsq(A, s_cat, rcond=None)

        return (a * tmpl + b).astype(np.float32)

    def residual(self, rt: np.ndarray, signal: np.ndarray) -> np.ndarray:
        """signal − adapted_template: isolates peaks, suppresses baseline+artifacts."""
        return (signal - self.adapt(rt, signal)).astype(np.float32)

    # --------------------------------------------------- inhibit detection

    def detect_inhibit(self, threshold_sigma: float = 5.0,
                       merge_gap_min: float = 0.05) -> list[tuple[float, float]]:
        """
        Locate inhibit (valve-switch artifact) windows from the blank template
        itself — not from sample residuals.

        Artifacts appear in every blank at the same RT positions; analytical
        peaks appear only in samples. Regions where |template − template_baseline|
        exceeds threshold_sigma × mean_std are flagged as inhibit windows.

        Returns list of (rt_start_min, rt_end_min).
        """
        if self.template is None:
            raise RuntimeError("Call fit() or load() first.")

        # Estimate the smooth baseline of the template (heavy SG smooth)
        dt_s = 27.0 * 60.0 / len(self.template)   # seconds per sample
        sg_len = max(5, int(30.0 / dt_s))          # 30-second smoothing window
        if sg_len % 2 == 0:
            sg_len += 1
        tmpl_baseline = savgol_filter(self.template, sg_len, polyorder=2)

        # Deviation of template from its own smooth baseline
        noise_floor = float(self.std.mean()) + 1e-3
        z = np.abs(self.template - tmpl_baseline) / noise_floor

        above = z > threshold_sigma

        # Extract contiguous True segments
        windows: list[tuple[float, float]] = []
        in_win = False
        t_start = 0.0
        for i, flag in enumerate(above):
            rt_i = float(_RT_GRID[i])
            if flag and not in_win:
                t_start, in_win = rt_i, True
            elif not flag and in_win:
                windows.append((t_start, rt_i))
                in_win = False
        if in_win:
            windows.append((t_start, float(_RT_GRID[-1])))

        # Merge windows closer than merge_gap_min
        merged: list[tuple[float, float]] = []
        for w in windows:
            if merged and w[0] - merged[-1][1] < merge_gap_min:
                merged[-1] = (merged[-1][0], w[1])
            else:
                merged.append(w)

        return merged

    # ------------------------------------------------- persistence

    def save(self, path: Path | str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"template": self.template,
                         "std":      self.std,
                         "n_blanks": self.n_blanks}, f)

    @classmethod
    def load(cls, path: Path | str) -> "BlankTemplate":
        obj = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj.template  = data["template"]
        obj.std       = data["std"]
        obj.n_blanks  = data.get("n_blanks", 0)
        return obj
