"""Build training datasets grouped by chromatographic resolution."""

from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter

from .loader import load_cdf, load_ch, read_mcescher_peaks

WINDOW_SAMPLES = 512

# Groups of peaks that are not baseline-separated share one window and one CNN.
# Each group: (window_start_min, window_end_min, [peak_names in elution order])
PEAK_GROUPS: dict[str, tuple[float, float, list[str]]] = {
    "DekanThiophen":     (3.90,  5.10,  ["Dekan", "Thiophen"]),
    "Thiazol":           (7.70,  8.50,  ["Thiazol"]),
    "Unk9":              (9.20,  10.10, ["unknown"]),
    "Ethylhexanol":      (10.10, 11.00, ["2-Ethylhexanol"]),
    "MethylDecanoat":    (11.00, 12.00, ["Methyl Decanoat"]),
    "LauricNaphtalin":   (12.00, 13.20, ["Lauric Aldehyd", "Naphtalin"]),
    "MethylMyristate":   (13.80, 14.70, ["Methyl Myristate"]),
    "MethylStearatePCB": (15.90, 17.60, ["Methyl Stearate", "PCB No11"]),
}

# Reverse lookup: peak name → group name
PEAK_TO_GROUP: dict[str, str] = {
    peak: group
    for group, (_, _, peaks) in PEAK_GROUPS.items()
    for peak in peaks
}

# CDF files known to be contaminated or pathological — excluded from training.
EXCLUDED_FILES: set[str] = {
    "UNIS_FID1096692.cdf",
    "UNIS_FID1096700.cdf",
    "UNIS_FID1083208.cdf",
    "UNIS_FID1062141.cdf",
    "UNIS_FID1065975.cdf",
    "UNIS_FID1077488.cdf",
    "UNIS_FID1086840.cdf",
    "UNIS_FID1082334.cdf",
    "UNIS_FID1081032.cdf",
    "UNIS_FID1061032.cdf",
    "UNIS_FID1089657.cdf",
    "UNIS_FID_9000002_974959.cdf",
}

INHIBIT_WINDOWS: list[tuple[float, float]] = [
    (0.001, 0.55),
    (21.65, 22.25),
    (24.15, 24.40),
]

_PEAK_MARGIN = 0.05
_BASELINE_SECTIONS: list[tuple[float, float]] = [
    (0.55,                  0.60  - _PEAK_MARGIN),
    (3.30,                  4.00  - _PEAK_MARGIN),
    (7.00  + _PEAK_MARGIN,  15.10 - _PEAK_MARGIN),
    (17.30 + _PEAK_MARGIN,  21.65),
    (22.25,                 24.15),
    (24.40,                 99.0),
]

# ---------------------------------------------------------------------------
# Field instrument dataset — light hydrocarbons
# ---------------------------------------------------------------------------

# Peak windows from method_UNIS.yaml (RT_ref ± RT_window)
HC_PEAK_GROUPS: dict[str, tuple[float, float, list[str]]] = {
    "Methane":  (1.17, 1.57, ["Methane"]),
    "Ethane":   (1.83, 2.23, ["Ethane"]),
    "Propane":  (5.34, 5.94, ["Propane"]),
    "Butanes":  (15.39, 16.63, ["iso-Butane", "n-Butane"]),
}

# Baseline sections: gaps between inhibit end [1.10] / peaks / inhibit start [20.38]
HC_BASELINE_SECTIONS: list[tuple[float, float]] = [
    (1.10,  1.17 - _PEAK_MARGIN),   # before Methane
    (1.57 + _PEAK_MARGIN, 1.83 - _PEAK_MARGIN),   # Methane → Ethane
    (2.23 + _PEAK_MARGIN, 5.34 - _PEAK_MARGIN),   # Ethane → Propane
    (5.94 + _PEAK_MARGIN, 15.39 - _PEAK_MARGIN),  # Propane → Butanes
    (16.63 + _PEAK_MARGIN, 20.38),                 # Butanes → inhibit
]


def fit_baseline(rt: np.ndarray, signal: np.ndarray,
                 smooth_s: float = 5.0,
                 min_width_min: float = 0.3,
                 baseline_sections: list[tuple[float, float]] | None = None,
                 ) -> np.ndarray:
    """Estimate a per-run baseline from valid baseline sections using derivatives."""
    sections = baseline_sections if baseline_sections is not None else _BASELINE_SECTIONS
    dt_s   = float(np.median(np.diff(rt))) * 60.0
    sg_len = max(5, int(smooth_s / dt_s))
    if sg_len % 2 == 0:
        sg_len += 1

    deriv_rt:  list[float] = []
    deriv_val: list[float] = []
    level_rt:  list[float] = []
    level_val: list[float] = []

    for w_start, w_end in sections:
        if (w_end - w_start) < min_width_min:
            continue
        mask = (rt >= w_start) & (rt <= min(w_end, rt[-1]))
        n    = int(mask.sum())
        if n < 5:
            continue
        seg_rt  = rt[mask]
        seg_sig = signal[mask]
        wlen    = sg_len if sg_len <= n else (n if n % 2 == 1 else n - 1)

        smoothed = savgol_filter(seg_sig, wlen, polyorder=2)
        deriv    = savgol_filter(seg_sig, wlen, polyorder=2,
                                 deriv=1, delta=dt_s)

        deriv_rt.extend(seg_rt.tolist())
        deriv_val.extend(deriv.tolist())
        level_rt.extend(seg_rt.tolist())
        level_val.extend(smoothed.tolist())

    if not deriv_rt:
        return np.zeros_like(signal, dtype=np.float32)

    order   = np.argsort(deriv_rt)
    d_rt    = np.array(deriv_rt)[order]
    d_val   = np.array(deriv_val)[order]
    deriv_full = np.interp(rt, d_rt, d_val)

    dt_arr = np.diff(rt) * 60.0
    shape  = np.concatenate([[0.0], np.cumsum(deriv_full[:-1] * dt_arr)])

    l_order = np.argsort(level_rt)
    l_rt    = np.array(level_rt)[l_order]
    l_val   = np.array(level_val)[l_order]

    offsets: list[float] = []
    for w_start, w_end in sections:
        if (w_end - w_start) < min_width_min:
            continue
        mask = (rt >= w_start) & (rt <= min(w_end, rt[-1]))
        if mask.sum() < 4:
            continue
        smoothed_here = np.interp(rt[mask], l_rt, l_val)
        offsets.append(float(np.median(smoothed_here - shape[mask])))

    constant = float(np.median(offsets)) if offsets else 0.0
    return (shape + constant).astype(np.float32)


def _extract_window(
    rt: np.ndarray,
    signal: np.ndarray,
    rt_start: float,
    rt_end: float,
) -> tuple[np.ndarray, float, float] | None:
    """Cut [rt_start, rt_end] from signal and resample to WINDOW_SAMPLES.

    Returns (resampled_window, amplitude, window_width_s) or None.
    """
    mask = (rt >= rt_start) & (rt <= rt_end)
    if mask.sum() < 8:
        return None
    seg            = signal[mask]
    amplitude      = float(seg.max() - seg.min())
    window_width_s = float((rt_end - rt_start) * 60.0)
    x_old          = np.linspace(0.0, 1.0, len(seg))
    x_new          = np.linspace(0.0, 1.0, WINDOW_SAMPLES)
    resampled      = np.interp(x_new, x_old, seg).astype(np.float32)
    return resampled, amplitude, window_width_s


def _normalise(window: np.ndarray, amplitude: float) -> np.ndarray:
    """Min-max normalise corrected-signal window to [0, 1]."""
    lo = window.min()
    if amplitude < 1e-6:
        return np.zeros_like(window)
    return ((window - lo) / amplitude).astype(np.float32)


def _normalise_baseline(baseline_window: np.ndarray, amplitude: float) -> np.ndarray:
    """Normalise baseline window by the corrected-signal amplitude.

    Preserves the scale relationship between baseline and peak: a baseline that
    is 10 % of the peak amplitude appears as ~0.1 in this channel.
    """
    if amplitude < 1e-6:
        return np.zeros_like(baseline_window)
    return (baseline_window / amplitude).astype(np.float32)


def normalise_window(window: np.ndarray, amplitude: float) -> np.ndarray:
    return _normalise(window, amplitude)


def normalise_baseline(baseline_window: np.ndarray, amplitude: float) -> np.ndarray:
    return _normalise_baseline(baseline_window, amplitude)


_MIN_CLS_AREA = 1.0   # mV·s — labels below this are numerical noise


def build_group_dataset(
    cdf_dir: str | Path,
    group_name: str,
    peaks_csv: str | Path | None = None,
    pattern: str = "*.cdf",
    label_table: dict | None = None,
    excluded: set[str] | None = None,
    peak_groups: dict | None = None,
    baseline_sections: list[tuple[float, float]] | None = None,
    cv_table: dict | None = None,
    max_label_cv_pct: float = float("inf"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build a training dataset for one peak group from CDF files.

    Returns
    -------
    X          : (N, WINDOW_SAMPLES, 2)  two-channel windows [corrected, baseline]
    Y          : (N, n_peaks)            log(area_cons) targets
    amplitudes : (N,)                    window amplitude in mV
    widths     : (N,)                    window width in seconds
    filenames  : list of N CDF filenames
    """
    groups = peak_groups if peak_groups is not None else PEAK_GROUPS
    if group_name not in groups:
        raise ValueError(f"Unknown group '{group_name}'. Known: {list(groups)}")

    rt_start, rt_end, peak_names = groups[group_name]
    n_peaks  = len(peak_names)
    cdf_dir  = Path(cdf_dir)
    _excluded = EXCLUDED_FILES if excluded is None else excluded

    if label_table is None:
        if peaks_csv is None:
            peaks_csv = cdf_dir / "mcescher_peaks.csv"
        label_table = read_mcescher_peaks(peaks_csv)

    X_list, Y_list, amp_list, ww_list, files = [], [], [], [], []

    for cdf_path in sorted(cdf_dir.glob(pattern)):
        if cdf_path.name in _excluded:
            continue
        named = label_table.get(cdf_path.name, {})
        if not all(p in named for p in peak_names):
            continue
        if any(named[p] < _MIN_CLS_AREA for p in peak_names):
            continue

        # drop high-CV labels (near LOQ)
        if cv_table is not None and max_label_cv_pct < float("inf"):
            cvs = cv_table.get(cdf_path.name, {})
            if any(cvs.get(p, float("inf")) > max_label_cv_pct for p in peak_names):
                continue

        rt, raw_signal = load_cdf(cdf_path)
        baseline = fit_baseline(rt, raw_signal, baseline_sections=baseline_sections)
        signal   = raw_signal - baseline

        result      = _extract_window(rt, signal,   rt_start, rt_end)
        base_result = _extract_window(rt, baseline, rt_start, rt_end)
        if result is None or base_result is None:
            continue

        window,      amplitude, width_s = result
        base_window, _,         _       = base_result

        normed      = _normalise(window, amplitude)
        normed_base = _normalise_baseline(base_window, amplitude)

        log_targets = np.array(
            [np.log(float(named[p])) for p in peak_names], dtype=np.float32
        )

        X_list.append(np.stack([normed, normed_base], axis=-1))
        Y_list.append(log_targets)
        amp_list.append(amplitude)
        ww_list.append(width_s)
        files.append(cdf_path.name)

    if not X_list:
        raise RuntimeError(f"No data for group '{group_name}' in {cdf_dir}")

    return (
        np.stack(X_list).astype(np.float32),
        np.stack(Y_list).astype(np.float32),
        np.array(amp_list, dtype=np.float32),
        np.array(ww_list,  dtype=np.float32),
        files,
    )


def build_group_dataset_ch(
    d_dirs: list[Path],
    group_name: str,
    label_table: dict,
    cv_table: dict | None = None,
    max_label_cv_pct: float = float("inf"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build a training dataset for one peak group from Agilent .D directories.

    Returns
    -------
    X          : (N, WINDOW_SAMPLES, 2)  two-channel windows [corrected, baseline]
    Y          : (N, n_peaks)            log(area_cons) targets
    amplitudes : (N,)                    window amplitude in mV
    widths     : (N,)                    window width in seconds
    filenames  : list of N chrom names
    """
    if group_name not in PEAK_GROUPS:
        raise ValueError(f"Unknown group '{group_name}'. Known: {list(PEAK_GROUPS)}")

    rt_start, rt_end, peak_names = PEAK_GROUPS[group_name]

    X_list, Y_list, amp_list, ww_list, files = [], [], [], [], []

    for d_dir in sorted(d_dirs):
        chrom = d_dir.name
        # skip blank runs (MMDD_0_*.D)
        parts = chrom.split("_")
        if len(parts) >= 2 and parts[1] == "0":
            continue

        named = label_table.get(chrom, {})
        if not all(p in named for p in peak_names):
            continue

        # drop high-CV labels (near LOQ)
        if cv_table is not None and max_label_cv_pct < float("inf"):
            cvs = cv_table.get(chrom, {})
            if any(cvs.get(p, float("inf")) > max_label_cv_pct for p in peak_names):
                continue

        # drop near-zero labels (avoids log divergence)
        if any(named[p] < _MIN_CLS_AREA for p in peak_names):
            continue

        try:
            rt, raw_signal = load_ch(d_dir)
        except Exception:
            continue

        baseline = fit_baseline(rt, raw_signal)
        signal   = raw_signal - baseline

        result      = _extract_window(rt, signal,   rt_start, rt_end)
        base_result = _extract_window(rt, baseline, rt_start, rt_end)
        if result is None or base_result is None:
            continue

        window,      amplitude, width_s = result
        base_window, _,         _       = base_result

        normed      = _normalise(window, amplitude)
        normed_base = _normalise_baseline(base_window, amplitude)

        log_targets = np.array(
            [np.log(float(named[p])) for p in peak_names], dtype=np.float32
        )

        X_list.append(np.stack([normed, normed_base], axis=-1))
        Y_list.append(log_targets)
        amp_list.append(amplitude)
        ww_list.append(width_s)
        files.append(chrom)

    if not X_list:
        raise RuntimeError(f"No data for group '{group_name}'")

    return (
        np.stack(X_list).astype(np.float32),
        np.stack(Y_list).astype(np.float32),
        np.array(amp_list, dtype=np.float32),
        np.array(ww_list,  dtype=np.float32),
        files,
    )


def train_val_split(
    X: np.ndarray,
    Y: np.ndarray,
    amplitudes: np.ndarray,
    window_widths: np.ndarray,
    filenames: list,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple:
    """Random split. Returns (X_tr, Y_tr, amp_tr, ww_tr, files_tr,
                              X_val, Y_val, amp_val, ww_val, files_val)."""
    rng   = np.random.default_rng(seed)
    idx   = rng.permutation(len(X))
    n_val = max(1, int(len(X) * val_fraction))
    vi, ti = idx[:n_val], idx[n_val:]
    return (
        X[ti],  Y[ti],  amplitudes[ti],  window_widths[ti],  [filenames[i] for i in ti],
        X[vi],  Y[vi],  amplitudes[vi],  window_widths[vi],  [filenames[i] for i in vi],
    )
