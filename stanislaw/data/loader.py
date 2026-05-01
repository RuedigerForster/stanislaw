"""Load CDF chromatogram files and peak tables."""

from pathlib import Path
import csv
import numpy as np
import netCDF4 as nc
import rainbow as rb

# ChemStation formula names → human names used throughout the pipeline
CDF_PEAK_NAMES = {
    "CH4":     "Methane",
    "C2H6":    "Ethane",
    "C3H8":    "Propane",
    "i-C4H10": "iso-Butane",
    "n-C4H10": "n-Butane",
}


def load_cdf(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (rt_min, signal_mV) for a single-channel GC-FID CDF file."""
    with nc.Dataset(path, "r") as ds:
        delay    = float(ds.variables["actual_delay_time"][:])
        interval = float(ds.variables["actual_sampling_interval"][:])
        signal   = ds.variables["ordinate_values"][:].filled(np.nan)
    n = len(signal)
    rt_s = delay + np.arange(n, dtype=np.float64) * interval
    return (rt_s / 60.0).astype(np.float32), signal.astype(np.float32)


def load_ch(d_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (rt_min, signal) for an Agilent .D directory (FID3A.ch)."""
    d = rb.read(str(d_dir))
    fid = d.get_detector("FID")[0]
    rt = fid.xlabels.astype(np.float32)
    signal = fid.data[:, 0].astype(np.float32)
    return rt, signal


def _parse_cdf_name(raw_row: np.ndarray) -> str:
    """Extract the ASCII compound name from a fixed-length CDF character row."""
    name = ""
    for b in bytes(raw_row):
        c = chr(b)
        if c.isascii() and c.isprintable() and c not in (" ", "\t"):
            name += c
        elif name:
            break
    return name


def read_embedded_peaks(
    path: str | Path,
) -> list[tuple[str, float, float]]:
    """
    Read the Empower peak table embedded in a CDF file.

    Returns list of (peak_name, rt_min, area_mVs) for known compounds only.
    Files exported without integration (empty table) return [].
    """
    with nc.Dataset(path, "r") as ds:
        areas     = ds.variables["peak_area"][:].filled(0.0)
        rts_s     = ds.variables["peak_retention_time"][:].filled(0.0)
        names_raw = ds.variables["peak_name"][:]

    results = []
    for i, (rt_s, area) in enumerate(zip(rts_s, areas)):
        if area <= 0.0:
            continue
        formula = _parse_cdf_name(names_raw[i])
        name = CDF_PEAK_NAMES.get(formula)
        if name:
            results.append((name, float(rt_s) / 60.0, float(area)))
    return results


def read_mcescher_peaks(
    csv_path: str | Path,
    with_cv: bool = False,
) -> dict | tuple[dict, dict]:
    """
    Load a mcescher_peaks.csv produced by compare_empower.R.

    Returns {chrom_filename: {peak_name: area_cons}} for named peaks only.
    Unnamed peaks (name == "NA") and non-positive areas are dropped.

    If with_cv=True, returns (area_table, cv_table) where
    cv_table = {chrom: {peak_name: area_cv_pct}}.
    """
    table:    dict[str, dict[str, float]] = {}
    cv_table: dict[str, dict[str, float]] = {}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            chrom = row["chrom"].strip('"')
            name  = row["name"].strip('"')
            if name == "NA":
                continue
            try:
                area = float(row["area_cons"])
                cv   = float(row["area_cv_pct"])
            except (ValueError, KeyError):
                continue
            if area <= 0.0:
                continue
            table.setdefault(chrom, {})[name] = area
            cv_table.setdefault(chrom, {})[name] = cv
    if with_cv:
        return table, cv_table
    return table


def read_empower_peaks_from_dir(
    cdf_dir: str | Path,
    pattern: str = "*.cdf",
) -> dict[str, dict[str, float]]:
    """
    Build a label table from Empower areas embedded in CDF files.

    Returns the same {filename: {peak_name: area}} format as read_mcescher_peaks,
    so it can be passed as label_table to build_group_dataset.
    """
    table: dict[str, dict[str, float]] = {}
    for path in sorted(Path(cdf_dir).glob(pattern)):
        peaks = read_embedded_peaks(path)
        if peaks:
            table[path.name] = {name: area for name, _, area in peaks}
    return table


def load_cdf_dir(
    directory: str | Path,
    pattern: str = "UNIS_FID*.cdf",
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load all matching CDF files. Returns {filename: (rt, signal)}."""
    directory = Path(directory)
    return {p.name: load_cdf(p) for p in sorted(directory.glob(pattern))}


# ---------------------------------------------------------------------------
# UDE dataset loader
# ---------------------------------------------------------------------------

import re as _re

# Known defective vials (~50% of expected concentration — sample prep error).
UDE_DEFECTIVE_VIALS: set[tuple[float, int]] = {
    (125.0, 2),
    (1000.0, 2),
}


def parse_ude_sample_name(sample_name: str) -> dict:
    """
    Parse the sample_name attribute from a UDE CDF file.

    Returns a dict with keys:
        is_blank        bool
        concentration   float | None   nominal concentration in µg/mL
        replicate       int  | None    replicate index (1 or 2)
        defective       bool           True for known defective vials
    """
    s = sample_name.strip()
    if s == "MeOH":
        return dict(is_blank=True, concentration=None,
                    replicate=None, defective=False)

    # sample_name format: 'XXX 5\xffg/mL_1'  (\xff = mangled µ, any non-ASCII byte)
    m = _re.match(r"\w+\s+([\d.]+)[^\d/]+g/mL_(\d+)", s)
    if not m:
        return dict(is_blank=False, concentration=None,
                    replicate=None, defective=False)

    conc = float(m.group(1))
    rep  = int(m.group(2))
    defective = (conc, rep) in UDE_DEFECTIVE_VIALS
    return dict(is_blank=False, concentration=conc,
                replicate=rep, defective=defective)


def read_ude_compound_table(csv_path: str | Path) -> list[tuple[str, float]]:
    """
    Read peak_names_RT.csv (semicolon-separated, German decimal comma).

    Returns list of (compound_name, rt_min) sorted by RT, excluding blanks.
    """
    compounds = []
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for row in reader:
            name = row.get("CompoundName", "").strip()
            rt_s = row.get("RetentionTime", "").strip().replace(",", ".")
            if not name or not rt_s:
                continue
            try:
                compounds.append((name, float(rt_s)))
            except ValueError:
                continue
    return sorted(compounds, key=lambda x: x[1])


def load_ude_sample(
    aia_dir: str | Path,
    compound_table: list[tuple[str, float]] | None = None,
    rt_tol_min: float = 0.15,
) -> dict:
    """
    Load one UDE AIA directory.

    Returns a dict with:
        aia_dir         Path
        rt              np.ndarray   retention time in minutes
        signal          np.ndarray   FID signal (pA)
        is_blank        bool
        concentration   float | None  nominal µg/mL
        replicate       int  | None
        defective       bool
        chemstation     dict[str, float]  compound → area (pA·s) from embedded
                        peak table, matched by RT; empty if compound_table=None
    """
    aia_dir  = Path(aia_dir)
    cdf_path = aia_dir / "SIGNAL01.cdf"

    with nc.Dataset(cdf_path, "r") as ds:
        delay    = float(ds.variables["actual_delay_time"][:])
        interval = float(ds.variables["actual_sampling_interval"][:])
        signal   = ds.variables["ordinate_values"][:].filled(np.nan)
        sname    = ds.getncattr("sample_name")

        # Embedded ChemStation peak table (RT in seconds, area in pA·s)
        try:
            peak_rts_s  = ds.variables["peak_retention_time"][:].filled(0.0)
            peak_areas  = ds.variables["peak_area"][:].filled(0.0)
        except KeyError:
            peak_rts_s = np.array([])
            peak_areas = np.array([])

    n   = len(signal)
    rt  = ((delay + np.arange(n, dtype=np.float64) * interval) / 60.0
           ).astype(np.float32)
    sig = signal.astype(np.float32)

    meta = parse_ude_sample_name(sname)

    # Match embedded peaks to compound names by nearest RT
    chemstation: dict[str, float] = {}
    if compound_table and len(peak_rts_s) > 0:
        peak_rts_min = np.array(peak_rts_s, dtype=np.float64) / 60.0
        for cname, crt in compound_table:
            dists = np.abs(peak_rts_min - crt)
            idx   = int(np.argmin(dists))
            if dists[idx] <= rt_tol_min and peak_areas[idx] > 0.0:
                chemstation[cname] = float(peak_areas[idx])

    return dict(
        aia_dir       = aia_dir,
        rt            = rt,
        signal        = sig,
        is_blank      = meta["is_blank"],
        concentration = meta["concentration"],
        replicate     = meta["replicate"],
        defective     = meta["defective"],
        chemstation   = chemstation,
    )


def load_ude_dir(
    directory: str | Path,
    compound_csv: str | Path | None = None,
    rt_tol_min: float = 0.15,
    include_blanks: bool = True,
    include_defective: bool = False,
) -> list[dict]:
    """
    Load all AIA directories in directory.

    Parameters
    ----------
    compound_csv      : path to peak_names_RT.csv; if None, chemstation dict
                        will be empty.
    include_blanks    : whether to include MeOH blank runs.
    include_defective : whether to include known defective vials
                        (125 µg/mL B and 1000 µg/mL B).

    Returns list of sample dicts from load_ude_sample, sorted by
    (concentration, replicate).
    """
    directory = Path(directory)
    compound_table = (read_ude_compound_table(compound_csv)
                      if compound_csv is not None else None)

    samples = []
    for aia in sorted(directory.glob("*.AIA")):
        s = load_ude_sample(aia, compound_table, rt_tol_min)
        if s["is_blank"] and not include_blanks:
            continue
        if s["defective"] and not include_defective:
            continue
        samples.append(s)

    # Sort: blanks first, then by concentration, then replicate
    def _key(s: dict):
        if s["is_blank"]:
            return (-1, 0)
        return (s["concentration"] or 0.0, s["replicate"] or 0)

    return sorted(samples, key=_key)
