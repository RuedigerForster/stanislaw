"""3-layer 1D CNN with Kalman smoothing and wavelet input encoding.

Input : (batch, WINDOW_SAMPLES, 2)
          channel 0 — baseline-corrected signal, min-max normalised to [0, 1]
          channel 1 — baseline estimate, normalised by corrected-signal amplitude

11 channels entering the conv blocks:
  [corrected_smooth, corrected_var, baseline_smooth, baseline_var,
   db_tail_narrow, db_front_narrow, db_tail_mid, db_front_mid,
   db_tail_broad, db_front_broad, mh_baseline]

Output: (batch, n_peaks)  — log(area_cons / mV·s), directly (no prior)
"""

import jax.numpy as jnp
from flax import linen as nn

from .layers import KalmanSmoothingLayer, DaubechiesLayer, MexHatLayer


class IntegrationCNN(nn.Module):
    n_peaks: int = 1

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        # x: (batch, T, 2) — [corrected, baseline]

        # Kalman: (batch, T, 2) → (batch, T, 4)
        # output channels: corrected_smooth, corrected_var, baseline_smooth, baseline_var
        x = KalmanSmoothingLayer()(x)

        corrected_smooth = x[..., 0]   # (batch, T)
        baseline_smooth  = x[..., 2]   # (batch, T)

        # Daubechies db6 on corrected signal — 3 scales × 2 orientations (tailing + fronting)
        mh_corr = DaubechiesLayer(wavelet="db6", kernel_sizes=(49, 121, 301))(corrected_smooth)  # (batch, T, 6)
        # Ricker (symmetric) on baseline — broad scale only, baseline curvature is symmetric
        mh_base = MexHatLayer(sigmas=(80,))(baseline_smooth)                                     # (batch, T, 1)

        # All 11 channels: (batch, T, 11)
        x = jnp.concatenate([x, mh_corr, mh_base], axis=-1)

        # Conv blocks
        x = nn.Conv(features=32, kernel_size=(7,), padding="SAME")(x)
        x = nn.gelu(x)
        x = nn.max_pool(x, window_shape=(2,), strides=(2,), padding="VALID")

        x = nn.Conv(features=64, kernel_size=(5,), padding="SAME")(x)
        x = nn.gelu(x)
        x = nn.max_pool(x, window_shape=(2,), strides=(2,), padding="VALID")

        x = nn.Conv(features=128, kernel_size=(3,), padding="SAME")(x)
        x = nn.gelu(x)
        x = jnp.mean(x, axis=1)           # global average pool → (batch, 128)

        x = nn.Dense(64)(x)
        x = nn.gelu(x)
        x = nn.Dense(self.n_peaks)(x)     # (batch, n_peaks): log(area_cons)
        return x
