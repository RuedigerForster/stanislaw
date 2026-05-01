"""Batch stanislaw inference on Grob mix GC-FID data.

For each .D directory: load signal, run all CNN groups, write results to CSV.
Output columns: chrom, peak_name, area_stanislaw
"""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import csv
import pickle
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from stanislaw.data.loader import load_ch
from stanislaw.data.dataset import (
    _extract_window, _normalise, _normalise_baseline, fit_baseline,
)
from stanislaw.cnn.model import IntegrationCNN

DATA_DIR = Path("data/grob_mix")
CKPT_DIR    = Path("checkpoints")
OUT_CSV     = Path("exchange/stanislaw_peaks.csv")
GROUPS      = ["MethaneEthane", "Propane", "Butanes"]


def load_checkpoint(group: str) -> dict:
    with open(CKPT_DIR / f"{group}.pkl", "rb") as fh:
        return pickle.load(fh)


def predict_group(rt, signal, baseline, ckpt: dict) -> dict[str, float]:
    """Return {peak_name: area_mVs} for one group. Empty dict on failure."""
    rt_start   = ckpt["rt_start"]
    rt_end     = ckpt["rt_end"]
    peak_names = ckpt["peak_names"]
    params     = ckpt["params"]
    n_peaks    = len(peak_names)
    model      = IntegrationCNN(n_peaks=n_peaks)

    result      = _extract_window(rt, signal,   rt_start, rt_end)
    base_result = _extract_window(rt, baseline, rt_start, rt_end)
    if result is None or base_result is None:
        return {}

    window,      amplitude, _ = result
    base_window, _,         _ = base_result

    normed      = _normalise(window, amplitude)
    normed_base = _normalise_baseline(base_window, amplitude)
    X = jnp.array(
        np.stack([normed, normed_base], axis=-1)[np.newaxis]   # (1, 512, 2)
    )
    log_areas = np.array(model.apply(params, X)).reshape(n_peaks)
    areas     = np.exp(log_areas)

    return {name: float(areas[i]) for i, name in enumerate(peak_names)}


def main():
    checkpoints = {g: load_checkpoint(g) for g in GROUPS}

    d_dirs = sorted(p for p in DATA_DIR.rglob("*.D") if p.is_dir())
    total  = len(d_dirs)
    print(f"Found {total} .D directories.")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    ok = fail = 0

    with open(OUT_CSV, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["chrom", "peak_name", "area_stanislaw"])

        for i, d_dir in enumerate(d_dirs, 1):
            chrom = d_dir.name
            try:
                rt, raw_signal = load_ch(d_dir)
                baseline       = fit_baseline(rt, raw_signal)
                signal         = raw_signal - baseline
            except Exception as exc:
                print(f"[{i}/{total}] {chrom} ... load FAILED: {exc}")
                fail += 1
                continue

            peaks_found = 0
            for group, ckpt in checkpoints.items():
                try:
                    areas = predict_group(rt, signal, baseline, ckpt)
                except Exception as exc:
                    print(f"[{i}/{total}] {chrom} {group} ... predict FAILED: {exc}")
                    continue
                for peak_name, area in areas.items():
                    writer.writerow([chrom, peak_name, area])
                    peaks_found += 1

            if peaks_found > 0:
                ok += 1
            else:
                fail += 1

            if i % 50 == 0 or i == total:
                print(f"[{i}/{total}]  ok={ok}  fail={fail}")

    print(f"\nDone: {ok} OK, {fail} failed.")
    print(f"Output: {OUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
