"""
Classical chromatographic peak integration.

Implements the Empower Traditional algorithm:
  - BB  (Baseline → Baseline)   : isolated peak, straight baseline start→end
  - VV  (Valley  → Valley)      : fused pair, vertical drop at valley,
                                   projected cluster baseline start→end
  - BV / VB                     : mixed (one end resolved, one end fused)

Area is computed by the trapezoid rule on the baseline-corrected signal.
All RT values are in minutes; areas are returned in mV·s.

Reference: Empower 3 Theory Guide 715005481DE, §3.1.3.
"""

from __future__ import annotations
from enum import Enum

import numpy as np
from scipy.signal import find_peaks, savgol_filter


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

class IntegrationMethod(str, Enum):
    BB      = "BB"       # isolated peak
    VV      = "VV"       # both ends at valley
    BV      = "BV"       # left on baseline, right at valley
    VB      = "VB"       # left at valley, right on baseline
    BB_BB   = "BB+BB"    # two resolved peaks, each integrated BB
    FALLBACK = "FALLBACK" # fewer apices than expected


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _trapz(signal: np.ndarray, rt_min: np.ndarray) -> float:
    """Trapezoid rule; rt_min in minutes → result in mV·s."""
    dt = np.diff(rt_min) * 60.0          # min → s
    return float(np.sum((signal[:-1] + signal[1:]) / 2.0 * dt))


def _projected_baseline(signal: np.ndarray) -> np.ndarray:
    """Straight line from signal[0] to signal[-1]."""
    return np.linspace(float(signal[0]), float(signal[-1]), len(signal))


def _find_apices(signal: np.ndarray, n_wanted: int) -> np.ndarray:
    """
    Return indices of the n_wanted tallest local maxima, sorted by position.

    Primary: scipy find_peaks (requires signal > 0 at apex).
    Fallback: when fewer than n_wanted distinct maxima are found (e.g. two
    chromatographic peaks fully merged into one broad feature), the smoothed
    second derivative is searched for its most-negative local minima — these
    correspond to the inflection-enclosed apex of each hidden shoulder.
    """
    peaks, props = find_peaks(signal, height=0.0)
    if len(peaks) >= n_wanted:
        order  = np.argsort(props["peak_heights"])[::-1]
        chosen = peaks[order[:n_wanted]]
        return np.sort(chosen)

    # ── second-derivative shoulder detection ────────────────────────────────
    n    = len(signal)
    wlen = max(5, min(51, n // 10))
    if wlen % 2 == 0:
        wlen -= 1

    d2       = savgol_filter(signal.astype(np.float64), wlen, polyorder=3, deriv=2)
    d2_mins, _ = find_peaks(-d2)            # minima of d2  →  concave-down apices

    if len(d2_mins) >= n_wanted:
        order  = np.argsort(d2[d2_mins])   # most negative curvature first
        return np.sort(d2_mins[order[:n_wanted]])

    # Merge candidates from both methods and pick by signal height
    seed = int(np.argmax(signal)) if len(peaks) == 0 else int(peaks[np.argmax(props["peak_heights"])])
    candidates = np.unique(np.concatenate([[seed], d2_mins]))
    if len(candidates) >= n_wanted:
        order = np.argsort(signal[candidates])[::-1]
        return np.sort(candidates[order[:n_wanted]])

    return np.array([seed])


def _fwhm_samples(signal: np.ndarray, apex: int) -> float:
    """Half-maximum width in samples (linear interpolation at half-height)."""
    h    = float(signal[apex])
    half = h / 2.0
    # left crossing
    left = apex
    while left > 0 and signal[left] >= half:
        left -= 1
    # right crossing
    right = apex
    while right < len(signal) - 1 and signal[right] >= half:
        right += 1
    return float(right - left)


def _is_fused(signal: np.ndarray, a1: int, a2: int) -> bool:
    """
    Empower §3.1.3.1: peaks are fused when W_wider / W_gap >= 3.0.

    W_wider = max(FWHM_1, FWHM_2) in samples
    W_gap   = inter-apex distance minus half-widths of each peak
    """
    w1      = _fwhm_samples(signal, a1)
    w2      = _fwhm_samples(signal, a2)
    w_wider = max(w1, w2)
    w_gap   = (a2 - a1) - (w1 / 2.0 + w2 / 2.0)
    if w_gap <= 0:
        return True
    return (w_wider / w_gap) >= 3.0


def _valley_idx(signal: np.ndarray, a1: int, a2: int) -> int:
    """Index of the valley point between two apices in the projected-baseline-corrected signal."""
    baseline  = _projected_baseline(signal)
    corrected = signal - baseline
    return a1 + int(np.argmin(corrected[a1 : a2 + 1]))


# ---------------------------------------------------------------------------
# Integration primitives
# ---------------------------------------------------------------------------

def _integrate_bb(rt: np.ndarray, signal: np.ndarray) -> float:
    """BB: project baseline start→end, integrate above it."""
    baseline  = _projected_baseline(signal)
    corrected = signal - baseline
    return max(0.0, _trapz(corrected, rt))


def _integrate_vv(
    rt: np.ndarray,
    signal: np.ndarray,
    a1: int,
    a2: int,
) -> tuple[float, float]:
    """
    VV: project cluster baseline start→end, split at valley with a vertical
    drop line.  Returns (area_peak1, area_peak2) in mV·s.
    """
    baseline  = _projected_baseline(signal)
    corrected = signal - baseline
    vi        = _valley_idx(signal, a1, a2)       # valley in original indices

    area1 = max(0.0, _trapz(corrected[: vi + 1], rt[: vi + 1]))
    area2 = max(0.0, _trapz(corrected[vi :],      rt[vi :]))
    return area1, area2


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classical_integrate(
    rt:      np.ndarray,
    signal:  np.ndarray,
    n_peaks: int,
) -> tuple[np.ndarray, IntegrationMethod]:
    """
    Compute classical peak areas from a baseline-corrected window segment.

    Parameters
    ----------
    rt      : (N,) retention times in minutes (original sampling, not resampled)
    signal  : (N,) baseline-corrected signal in mV
    n_peaks : expected number of peaks in this window (1 or 2)

    Returns
    -------
    areas  : np.ndarray shape (n_peaks,) — areas in mV·s, elution order
    method : IntegrationMethod
    """
    rt     = np.asarray(rt,     dtype=np.float64).ravel()
    signal = np.asarray(signal, dtype=np.float64).ravel()

    # ── single-peak groups (Propane) ────────────────────────────────────────
    if n_peaks == 1:
        return np.array([_integrate_bb(rt, signal)]), IntegrationMethod.BB

    # ── two-peak groups (MethaneEthane, Butanes) ────────────────────────────
    apices = _find_apices(signal, 2)

    if len(apices) < 2:
        # Only one apex found — integrate BB and assign all area to peak 1
        area = _integrate_bb(rt, signal)
        return np.array([area, 0.0]), IntegrationMethod.FALLBACK

    a1, a2 = int(apices[0]), int(apices[1])

    if _is_fused(signal, a1, a2):
        areas = _integrate_vv(rt, signal, a1, a2)
        return np.array(areas), IntegrationMethod.VV
    else:
        # Resolved: split at the valley, BB each half independently
        vi    = _valley_idx(signal, a1, a2)
        area1 = _integrate_bb(rt[: vi + 1], signal[: vi + 1])
        area2 = _integrate_bb(rt[vi :],      signal[vi :])
        return np.array([area1, area2]), IntegrationMethod.BB_BB
