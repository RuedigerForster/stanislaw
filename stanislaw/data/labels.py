"""Thin compatibility shim — labels are now read directly from CDF files via loader.py."""

from .loader import read_embedded_peaks, CDF_PEAK_NAMES

__all__ = ["read_embedded_peaks", "CDF_PEAK_NAMES"]
