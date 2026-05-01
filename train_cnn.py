"""Train three group CNNs and evaluate against mcescher consensus areas."""

import os
os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
from pathlib import Path
import numpy as np
import pickle
import jax.numpy as jnp

from stanislaw.data.dataset import (
    build_group_dataset, train_val_split, compute_prior, PEAK_GROUPS
)
from stanislaw.data.baseline_qc import baseline_pca_qc, print_baseline_qc_report
from stanislaw.data.loader import read_empower_peaks_from_dir
from stanislaw.cnn.train import train

DATA_DIR = Path("/home/nvidiauser/Developments/mcescher_ML/data")
CKPT_DIR = Path("/home/nvidiauser/Developments/mcescher_ML/checkpoints")


def evaluate(params, model, X_val, Y_val, cls_val, amp_val, ww_val, peak_names, files_val):
    """
    Evaluate model on validation set.

    Y_val contains log-residuals: log(area_cons / prior).
    Recovery: area = prior × exp(model_output).
    prior = cls_area when classical succeeded, else amp × ww (see compute_prior).
    """
    pred_log = np.array(model.apply(params, jnp.array(X_val)))   # (N, n_peaks)

    results = {}
    for i, peak in enumerate(peak_names):
        prior     = compute_prior(cls_val[:, i], amp_val, ww_val)
        pred_area = np.exp(pred_log[:, i]) * prior
        true_area = np.exp(Y_val[:, i])    * prior   # exp(log(cons/prior)) * prior = cons
        rel_errs  = np.abs(pred_area - true_area) / true_area * 100
        worst     = np.argmax(rel_errs)
        results[peak] = {
            "median_pct": float(np.median(rel_errs)),
            "max_pct":    float(rel_errs[worst]),
            "worst_file": files_val[worst],
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--empower", action="store_true",
                        help="Train against Empower embedded areas instead of mcescher consensus")
    args = parser.parse_args()

    CKPT_DIR.mkdir(exist_ok=True)

    if args.empower:
        print("Label source: Empower (embedded CDF areas)")
        label_table = read_empower_peaks_from_dir(DATA_DIR)
    else:
        print("Label source: mcescher consensus (area_cons)")
        label_table = None

    print("Running baseline PCA QC …")
    qc = baseline_pca_qc(DATA_DIR)
    print_baseline_qc_report(qc)

    # Ethane (in MethaneEthane) and Butanes showed irreproducibility at 400 epochs
    GROUP_EPOCHS = {
        "MethaneEthane": 1200,
        "Propane":       400,
        "Butanes":       800,
    }

    all_results = {}

    for group_name, (rt_start, rt_end, peak_names) in PEAK_GROUPS.items():
        n_peaks = len(peak_names)
        epochs  = GROUP_EPOCHS.get(group_name, 400)
        print(f"\n{'='*58}")
        print(f"  {group_name}  [{rt_start}–{rt_end} min]  →  {n_peaks} output(s)")
        print(f"{'='*58}")

        X, Y, amp, ww, cls, files = build_group_dataset(DATA_DIR, group_name,
                                                          label_table=label_table)
        print(f"  {len(X)} windows  |  Y shape: {Y.shape}  |  cls shape: {cls.shape}")

        (X_tr, Y_tr, amp_tr, ww_tr, cls_tr, f_tr,
         X_val, Y_val, amp_val, ww_val, cls_val, f_val) = train_val_split(
            X, Y, amp, ww, cls, files
        )
        print(f"  train={len(X_tr)}  val={len(X_val)}")

        params, model, history = train(
            X_tr, Y_tr, X_val, Y_val,
            n_peaks=n_peaks, epochs=epochs, batch_size=16, lr=1e-3, verbose=True,
        )

        best_val = min(h["val_loss"] for h in history)
        metrics  = evaluate(params, model, X_val, Y_val, cls_val, amp_val, ww_val,
                            peak_names, f_val)
        all_results.update(metrics)

        print(f"\n  Best val MSE: {best_val:.5f}")
        for peak, m in metrics.items():
            print(f"  {peak:12s}  median={m['median_pct']:.2f}%  "
                  f"max={m['max_pct']:.2f}%  ({m['worst_file']})")

        ckpt_path = CKPT_DIR / f"{group_name}.pkl"
        with open(ckpt_path, "wb") as f:
            pickle.dump({"params": params, "group": group_name,
                         "peak_names": peak_names,
                         "rt_start": rt_start, "rt_end": rt_end}, f)

    print(f"\n{'='*58}")
    print(f"  SUMMARY")
    print(f"{'='*58}")
    print(f"  {'Peak':12s}  {'Median |err|%':>13s}  {'Max |err|%':>10s}")
    print(f"  {'-'*42}")
    for peak in ["Methane", "Ethane", "Propane", "iso-Butane", "n-Butane"]:
        if peak not in all_results:
            continue
        m    = all_results[peak]
        flag = "  ✓" if m["median_pct"] < 1.0 else ""
        print(f"  {peak:12s}  {m['median_pct']:13.2f}  {m['max_pct']:10.2f}{flag}")


if __name__ == "__main__":
    main()
