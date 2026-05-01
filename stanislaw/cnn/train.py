"""Training loop for IntegrationCNN using optax."""

from __future__ import annotations
import jax
import jax.numpy as jnp
import optax
import numpy as np
from typing import Any

from .model import IntegrationCNN

PyTree = Any


def _mse_loss(params: PyTree, model: IntegrationCNN,
              X: jnp.ndarray, Y: jnp.ndarray) -> jnp.ndarray:
    pred = model.apply(params, X)
    if Y.ndim == 1:
        pred = pred.squeeze(-1)
    return jnp.mean((pred - Y) ** 2)


def _make_train_step(model: IntegrationCNN, tx: optax.GradientTransformation):
    @jax.jit
    def step(params: PyTree, opt_state: PyTree,
             X: jnp.ndarray, Y: jnp.ndarray):
        loss, grads = jax.value_and_grad(_mse_loss)(params, model, X, Y)
        updates, opt_state_new = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state_new, loss
    return step


def train(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    *,
    n_peaks: int = 1,
    epochs: int = 400,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[PyTree, IntegrationCNN, list[dict]]:
    """Train IntegrationCNN on (X_tr, Y_tr) and evaluate on (X_val, Y_val).

    X shape: (N, WINDOW_SAMPLES, 2) — two-channel [corrected, baseline].
    Y shape: (N,) or (N, n_peaks)   — log(area_cons) targets.
    Returns (params, model, history).
    """
    model  = IntegrationCNN(n_peaks=n_peaks)
    rng    = jax.random.PRNGKey(seed)
    dummy  = jnp.ones((1, X_tr.shape[1], X_tr.shape[2]))
    params = model.init(rng, dummy)

    n_steps  = epochs * max(1, len(X_tr) // batch_size)
    schedule = optax.cosine_decay_schedule(lr, n_steps)
    tx       = optax.adam(schedule)
    opt_state   = tx.init(params)
    train_step  = _make_train_step(model, tx)

    X_tr_j  = jnp.array(X_tr)
    Y_tr_j  = jnp.array(Y_tr)
    X_val_j = jnp.array(X_val)
    Y_val_j = jnp.array(Y_val)

    rng_np  = np.random.default_rng(seed)
    history = []

    for epoch in range(1, epochs + 1):
        perm    = rng_np.permutation(len(X_tr))
        X_sh, Y_sh = X_tr_j[perm], Y_tr_j[perm]

        epoch_losses = []
        for start in range(0, len(X_tr), batch_size):
            Xb = X_sh[start:start + batch_size]
            Yb = Y_sh[start:start + batch_size]
            params, opt_state, loss = train_step(params, opt_state, Xb, Yb)
            epoch_losses.append(float(loss))

        train_loss = float(np.mean(epoch_losses))
        val_loss   = float(_mse_loss(params, model, X_val_j, Y_val_j))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if verbose and (epoch % 20 == 0 or epoch == 1):
            print(f"epoch {epoch:4d} | train MSE {train_loss:.5f} | val MSE {val_loss:.5f}")

    return params, model, history
