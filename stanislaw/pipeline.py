"""End-to-end inference pipeline: CDF → DETR peak detection → CNN area."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from typing import Any

from .data.loader import load_cdf
from .data.dataset import PEAK_RT
from .detr.detector import DETRDetector
from .cnn.predict import predict_area

PyTree = Any


def run(
    cdf_path: str | Path,
    params: PyTree,
    model,
    *,
    confidence: float = 0.5,
    half_min: float = 1.5,
    use_detr: bool = True,
) -> list[dict]:
    """
    Integrate all known peaks in a CDF file.

    Parameters
    ----------
    use_detr : if True, use DETR to find peak boundaries before passing the
               window to the CNN. If False, use the fixed PEAK_RT table
               (same as the training-time window extraction).

    Returns list of {peak_name, rt_left, rt_right, area_predicted}.
    """
    rt, signal = load_cdf(cdf_path)
    results = []

    detector = DETRDetector(confidence=confidence, half_min=half_min) if use_detr else None

    for peak_name, center_rt in PEAK_RT.items():
        if use_detr and detector is not None:
            detections = detector.detect(rt, signal, center_rt)
            if not detections:
                # fall back to fixed window if DETR finds nothing
                rt_l = center_rt - half_min
                rt_r = center_rt + half_min
            else:
                # pick the detection closest to the expected RT
                best = min(detections, key=lambda d: abs((d[0] + d[1]) / 2 - center_rt))
                rt_l, rt_r, _ = best
            area = predict_area(rt, signal, (rt_l + rt_r) / 2, params, model,
                                half_min=(rt_r - rt_l) / 2)
        else:
            rt_l = center_rt - half_min
            rt_r = center_rt + half_min
            area = predict_area(rt, signal, center_rt, params, model, half_min)

        results.append({
            "peak_name": peak_name,
            "rt_left":   rt_l,
            "rt_right":  rt_r,
            "area_predicted": area,
        })

    return results
