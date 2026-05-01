"""Inference: two-channel signal window → predicted peak areas."""

from __future__ import annotations
import numpy as np
import jax.numpy as jnp
from typing import Any

from .model import IntegrationCNN
from ..data.dataset import (
    WINDOW_SAMPLES, _extract_window, _normalise, _normalise_baseline,
)

PyTree = Any


def predict_area(
    rt: np.ndarray,
    corrected_signal: np.ndarray,
    baseline: np.ndarray,
    rt_start: float,
    rt_end: float,
    params: PyTree,
    model: IntegrationCNN,
) -> list[float] | None:
    """Extract a two-channel window, run the CNN, return areas in mV·s.

    Returns a list of n_peaks areas, or None if the window cannot be extracted.
    """
    result      = _extract_window(rt, corrected_signal, rt_start, rt_end)
    base_result = _extract_window(rt, baseline,         rt_start, rt_end)
    if result is None or base_result is None:
        return None

    window,      amplitude, _ = result
    base_window, _,         _ = base_result

    normed      = _normalise(window, amplitude)
    normed_base = _normalise_baseline(base_window, amplitude)
    X = jnp.array(
        np.stack([normed, normed_base], axis=-1)[np.newaxis]   # (1, 512, 2)
    )
    log_areas = np.array(model.apply(params, X)).reshape(-1)   # (n_peaks,)
    return [float(np.exp(a)) for a in log_areas]


def predict_batch(
    windows: np.ndarray,   # (N, WINDOW_SAMPLES, 2) — already normalised
    params: PyTree,
    model: IntegrationCNN,
) -> np.ndarray:
    """Return predicted areas (N, n_peaks) for a pre-built batch."""
    log_areas = np.array(model.apply(params, jnp.array(windows)))  # (N, n_peaks)
    return np.exp(log_areas)
