"""Train CNN groups on field instrument light hydrocarbon data.

Designed for Jetson Orin — CPU backend, small dataset, short run.
Labels from a mcescher_peaks.csv; signals from data/*.cdf.
"""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import pickle
from pathlib import Path
import numpy as np
import jax.numpy as jnp

from stanislaw.data.dataset import (
    build_group_dataset, train_val_split,
    HC_PEAK_GROUPS, HC_BASELINE_SECTIONS,
)
from stanislaw.data.loader import read_mcescher_peaks
from stanislaw.cnn.train import train

MAX_LABEL_CV_PCT = 5.0
DATA_DIR     = Path("data")
MCESCHER_CSV = DATA_DIR / "mcescher_peaks.csv"
CKPT_DIR     = Path("checkpoints_field")
EPOCHS       = 400


def evaluate(params, model, X_val: np.ndarray, Y_val: np.ndarray,
             peak_names: list[str]) -> dict:
    pred_log = np.array(model.apply(params, jnp.array(X_val)))
    results  = {}
    for i, peak in enumerate(peak_names):
        pred_area = np.exp(pred_log[:, i])
        true_area = np.exp(Y_val[:, i])
        rel_errs  = np.abs(pred_area - true_area) / true_area * 100
        results[peak] = {
            "median_pct": float(np.median(rel_errs)),
            "max_pct":    float(rel_errs.max()),
        }
    return results


def main():
    CKPT_DIR.mkdir(exist_ok=True)

    print("Loading mcescher labels …")
    label_table, cv_table = read_mcescher_peaks(MCESCHER_CSV, with_cv=True)
    print(f"  {len(label_table)} chromatograms with named peaks")

    all_results = {}

    for group_name, (rt_start, rt_end, peak_names) in HC_PEAK_GROUPS.items():
        n_peaks = len(peak_names)
        print(f"\n{'='*58}")
        print(f"  {group_name}  [{rt_start}–{rt_end} min]  →  {n_peaks} output(s)")
        print(f"{'='*58}")

        try:
            X, Y, amps, wws, files = build_group_dataset(
                DATA_DIR, group_name,
                label_table=label_table,
                peak_groups=HC_PEAK_GROUPS,
                baseline_sections=HC_BASELINE_SECTIONS,
                cv_table=cv_table,
                max_label_cv_pct=MAX_LABEL_CV_PCT,
            )
        except RuntimeError as e:
            print(f"  SKIP: {e}")
            continue

        X_tr, Y_tr, _, _, _, X_val, Y_val, _, _, _ = train_val_split(
            X, Y, amps, wws, files
        )
        print(f"  train={len(X_tr)}  val={len(X_val)}")

        params, model, history = train(
            X_tr, Y_tr, X_val, Y_val,
            n_peaks=n_peaks, epochs=EPOCHS, batch_size=8, lr=1e-3, verbose=True,
        )

        best_val = min(h["val_loss"] for h in history)
        metrics  = evaluate(params, model, X_val, Y_val, peak_names)
        all_results.update(metrics)

        print(f"\n  Best val MSE: {best_val:.5f}")
        for peak, m in metrics.items():
            print(f"  {peak:20s}  median={m['median_pct']:.2f}%  max={m['max_pct']:.2f}%")

        with open(CKPT_DIR / f"{group_name}.pkl", "wb") as fh:
            pickle.dump({
                "params":     params,
                "group":      group_name,
                "peak_names": peak_names,
                "rt_start":   rt_start,
                "rt_end":     rt_end,
            }, fh)
        print(f"  Saved: {CKPT_DIR}/{group_name}.pkl")

    print(f"\n{'='*58}  SUMMARY")
    print(f"  {'Peak':22s}  {'Median |err|%':>13s}  {'Max |err|%':>10s}")
    for peak, m in all_results.items():
        print(f"  {peak:22s}  {m['median_pct']:13.2f}  {m['max_pct']:10.2f}")


if __name__ == "__main__":
    main()
