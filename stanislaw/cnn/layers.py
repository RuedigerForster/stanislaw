"""Differentiable signal processing layers: Kalman smoother, Mexican hat, and Daubechies filters."""

import numpy as np
import jax
import jax.numpy as jnp
from flax import linen as nn


class KalmanSmoothingLayer(nn.Module):
    """Forward-backward RTS Kalman smoother, applied independently per channel.

    Learns log_q (process noise) and log_r (observation noise). Parameters are
    shared across input channels — same detector, same noise model.

    Random-walk state model:  s_t = s_{t-1} + w_t,  w_t ~ N(0, q)
    Observation model:        y_t = s_t + v_t,       v_t ~ N(0, r)

    Input : (batch, T, C)
    Output: (batch, T, 2*C) — interleaved [smoothed_c0, var_c0, smoothed_c1, var_c1, …]
    """

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        log_q = self.param("log_q", nn.initializers.constant(-2.0), ())
        log_r = self.param("log_r", nn.initializers.constant(0.0),  ())
        q = jnp.exp(log_q)
        r = jnp.exp(log_r)

        def smooth_one(signal_1d: jnp.ndarray):
            """RTS smoother for a single (T,) signal."""

            def fwd_step(carry, y_t):
                m, P = carry
                P_pred = P + q
                K      = P_pred / (P_pred + r)
                m_new  = m + K * (y_t - m)
                P_new  = (1.0 - K) * P_pred
                return (m_new, P_new), (m_new, P_new)

            _, (ms_f, Ps_f) = jax.lax.scan(
                fwd_step, (signal_1d[0], r), signal_1d
            )

            def bwd_step(carry, inputs):
                m_s, P_s   = carry
                m_f, P_f   = inputs
                P_pred     = P_f + q
                G          = P_f / P_pred
                m_s_new    = m_f + G * (m_s - m_f)
                P_s_new    = P_f + G ** 2 * (P_s - P_pred)
                return (m_s_new, P_s_new), (m_s_new, P_s_new)

            _, (ms_s_rev, Ps_s_rev) = jax.lax.scan(
                bwd_step,
                (ms_f[-1], Ps_f[-1]),
                (jnp.flip(ms_f[:-1], axis=0), jnp.flip(Ps_f[:-1], axis=0)),
            )
            ms = jnp.concatenate([jnp.flip(ms_s_rev, axis=0), ms_f[-1:]])
            Ps = jnp.concatenate([jnp.flip(Ps_s_rev, axis=0), Ps_f[-1:]])
            return ms, Ps

        smooth_batch = jax.vmap(smooth_one)

        outputs = []
        for c in range(x.shape[-1]):
            ms, Ps = smooth_batch(x[..., c])   # (batch, T) each
            outputs.append(ms)
            outputs.append(Ps)

        return jnp.stack(outputs, axis=-1)      # (batch, T, 2*C)


def _ricker_kernel(sigma: int) -> jnp.ndarray:
    """Ricker (Mexican hat) wavelet kernel, length 6σ+1, normalised to peak 1."""
    n = 6 * sigma + 1
    t = jnp.arange(-(n // 2), n // 2 + 1, dtype=jnp.float32)
    psi = (1.0 - (t / sigma) ** 2) * jnp.exp(-0.5 * (t / sigma) ** 2)
    return psi / jnp.abs(psi).max()


class MexHatLayer(nn.Module):
    """Fixed Ricker wavelet convolution at multiple scales. No learnable parameters.

    Applied to a single-channel (batch, T) input; outputs one channel per scale.

    Input : (batch, T)
    Output: (batch, T, len(sigmas))
    """
    sigmas: tuple = (8, 20, 50)

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        channels = []
        for sigma in self.sigmas:
            k    = _ricker_kernel(sigma)
            conv = jax.vmap(lambda s, k=k: jnp.convolve(s, k, mode="same"))
            channels.append(conv(x))
        return jnp.stack(channels, axis=-1)     # (batch, T, len(sigmas))


def _daubechies_kernels(wavelet_name: str, n: int) -> tuple:
    """Daubechies mother wavelet resampled to n points, both orientations.

    Returns (kernel_tailing, kernel_fronting).

    Standard Daubechies are minimum-phase (energy at start). Flipped (maximum-phase)
    matches rightward-tailed EGH peaks. Unflipped matches leftward-fronted peaks
    (column overload, void effects). Both are needed — the network learns which to use.

    Requires PyWavelets (pywt).
    """
    import pywt
    wav               = pywt.Wavelet(wavelet_name)
    _, psi, x         = wav.wavefun(level=8)          # (phi, psi, x) for orthogonal
    x_new             = np.linspace(float(x[0]), float(x[-1]), n)
    kernel            = np.interp(x_new, x.astype(np.float64), psi.astype(np.float64))
    kernel            = kernel / np.abs(kernel).max()
    k_tailing         = jnp.array(np.flip(kernel).astype(np.float32))   # rightward tail
    k_fronting        = jnp.array(kernel.astype(np.float32))             # leftward front
    return k_tailing, k_fronting


class DaubechiesLayer(nn.Module):
    """Fixed Daubechies wavelet convolution at multiple scales, both orientations.

    Each scale contributes two channels: tailing (flipped, EGH shape) and fronting
    (unflipped, overload/void shape). The network learns which orientation matters
    for each peak type.

    Input : (batch, T)
    Output: (batch, T, 2*len(kernel_sizes))
    """
    wavelet:      str   = "db6"
    kernel_sizes: tuple = (49, 121, 301)   # σ = 8, 20, 50 equivalent

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        channels = []
        for n in self.kernel_sizes:
            k_tail, k_front = _daubechies_kernels(self.wavelet, n)
            channels.append(jax.vmap(lambda s, k=k_tail:  jnp.convolve(s, k, mode="same"))(x))
            channels.append(jax.vmap(lambda s, k=k_front: jnp.convolve(s, k, mode="same"))(x))
        return jnp.stack(channels, axis=-1)    # (batch, T, 2*len(kernel_sizes))
