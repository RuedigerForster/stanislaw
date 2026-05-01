# stanislaw

<img src="Wow_signal.jpeg" width="400"/>

*WOW! signal printout, 1977. Credit: Big Ear Radio Observatory and North American AstroPhysical Observatory (NAAPO). Public domain.*

CNN-based chromatogram peak integrator that learns integration from a training set
of pre-integrated chromatograms. The label source is **mcescher** — an R package
that runs 15 baseline algorithms in parallel and attaches a GUM-compliant uncertainty
to every area. Labels with high ensemble uncertainty are excluded from training;
only areas where all baseline algorithms agree are used.

Named after Stanisław Lem. *His Master's Voice* (1968) poses the same epistemic
problem as chromatographic integration: a signal arrives, noise and meaning are
inseparable, and the automated response inevitably distorts the result.

---

## Architecture

The CNN operates on a two-channel signal window of fixed width (512 samples):

| Channel | Content |
|---|---|
| 0 | Baseline-corrected signal, min-max normalised to [0, 1] |
| 1 | Baseline estimate (derivative-based), normalised by peak amplitude |

Feeding both channels lets the network see the peak *and* the quality of the
baseline subtraction simultaneously. A curved or sloping baseline under a
co-eluting pair appears as a non-zero excursion in channel 1 at exactly the
right position — a direct quality signal the convolutional layers can act on.

### Signal processing front-end

Before the convolutional blocks, the raw input passes through two fixed
processing stages:

**Kalman smoothing layer** — a forward/backward RTS smoother with two learnable
scalar parameters (log process noise `log_q`, log observation noise `log_r`).
Applied identically to both input channels with shared parameters (same detector,
same noise model). Outputs four channels: smoothed signal, posterior variance,
smoothed baseline, baseline variance. The posterior variance is a learned
per-sample confidence indicator: high variance at a peak location signals noise
rather than chemistry. Both `log_q` and `log_r` are trained end-to-end; the
network learns the noise model that is optimal for integration, not for
reconstruction.

**Wavelet layer** — fixed convolutions applied to the Kalman-smoothed signals.
Two kernel families are used, matched to the distinct signal characteristics of
each channel.

*Corrected signal* — Daubechies db6 wavelets at three scales (kernel lengths 49,
121, 301 samples). Daubechies wavelets are asymmetric with compact support,
matching the asymmetric shape of exponentially-modified Gaussian (EGH)
chromatographic peaks. Both orientations are applied at each scale: the flipped
(maximum-phase) kernel responds to rightward-tailed peaks caused by slow
desorption; the unflipped (minimum-phase) kernel responds to leftward-fronted
peaks caused by column overload or void effects. This gives six Daubechies
channels; the network learns which orientation to weight for each peak type.

*Baseline channel* — Ricker (Mexican hat) wavelet at one broad scale (σ = 80
samples). The Ricker wavelet is the negative second derivative of a Gaussian:
it captures baseline curvature while suppressing offset and slope. Baseline
curvature is symmetric by construction (the derivative-based estimator produces
a smooth shape), so the symmetric Ricker is the correct matched filter here.

No parameters; all kernels are fixed analytical functions.

The eleven channels entering the convolutional blocks are:

```
corrected_smooth   corrected_var
baseline_smooth    baseline_var
db_tail_narrow     db_front_narrow
db_tail_mid        db_front_mid
db_tail_broad      db_front_broad
mh_baseline
```

### Convolutional blocks

Three layers of 1D convolution with GELU activations and max-pooling (×2 each),
followed by global average pooling and two dense layers. Output: `n_peaks` values,
one per co-eluting compound in the window.

### Output and loss

The network predicts **log(area / mV·s)** directly for each peak, with no
classical integration prior. Loss is MSE on log-area, which is equivalent to
minimising mean squared log-relative error — the natural metric for
multiplicative variation in peak areas. Training labels are filtered to
`area_cv_pct ≤ 5 %` (mcescher ensemble CV), ensuring the network never trains
on areas where the classical algorithms themselves disagree.

Prior designs used a multiplicative correction over a classical integrator
(`predicted_area = prior × exp(CNN_output)`). This caused catastrophic failures
whenever the classical integrator returned a near-zero area for a real peak
(baseline estimation failure). Direct log-area prediction eliminates this
failure mode entirely.

---

## Baseline estimation

The derivative-based baseline in `dataset.py` follows classical GC integration
logic: the signal derivative is computed in validated baseline sections (between
inhibit windows and peak windows), interpolated across the full run, and
integrated to recover the baseline shape. The integration constant is pinned from
the signal level at those same anchor sections.

This baseline is passed to the CNN as channel 1, not subtracted and discarded.
The network can therefore learn to partially self-correct for cases where the
baseline estimation was imperfect.

---

## Structure

```
stanislaw/
  cnn/
    layers.py        # KalmanSmoothingLayer, DaubechiesLayer, MexHatLayer
    model.py         # IntegrationCNN
    train.py         # Training loop (JAX/optax)
    predict.py       # Inference utilities
  data/
    dataset.py       # Window extraction, normalisation, dataset builders
    loader.py        # CDF / Agilent .D loaders, mcescher CSV reader
    baseline_qc.py   # PCA-based baseline outlier detection
    screening.py     # Training-file quality screening
  detr/              # Detection transformer experiments (QuanFormer)
  integration/       # Classical integration utilities
train_grob.py        # GPU training — Grob mix GC-FID dataset (Zenodo, 2693 runs)
train_field.py       # CPU training — field instrument light hydrocarbons (Jetson)
run_stanislaw.py     # Batch inference
split_dataset.py     # Sequence-level train/val split
```

---

## Training data

Labels come from mcescher. Only labels with `area_cv_pct ≤ 5 %` are used —
rows where the 15-algorithm ensemble disagrees more than this are too uncertain
to train on reliably.

### Grob mix — GPU training

The reference dataset (Grob mix GC-FID replicate injections, 2693 runs,
Agilent ChemStation .D format) is published on Zenodo:

> Görs, P. E., Schmitz, O., Forster, R. (2026). *Grob Mix GC-FID Replicate
> Injections for Atmospheric Pressure Peak Area Correction (APPAC) and
> Integration Benchmarking.*
> Zenodo. https://doi.org/10.5281/zenodo.19946728

```bash
python download_data.py
python -u train_grob.py
```

### Field instrument — Jetson / CPU training

In-service instrument dataset, light hydrocarbons (Methane, Ethane, Propane,
iso-Butane, n-Butane). CDF files in `data/`; mcescher labels in
`data/mcescher_peaks.csv`. Designed to run on Jetson Orin without GPU.

```bash
python -u train_field.py
```

---

## Software requirements

JAX 0.6.2, optax, flax, scipy, PyWavelets. On Jetson Orin (ARM64), install JAX
from platform-specific wheels before installing other dependencies.

---

## License

GPL-3.0-or-later. See LICENSE.
