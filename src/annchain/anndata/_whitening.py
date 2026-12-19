"""Whitening fitted on selected rows, with numpy: what it fitted is kept in ``uns`` under its ``out`` key."""

from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
from annchain_core import step
from anndata.acc import AdRef, GraphAcc, LayerAcc, MultiAcc

from annchain._utils import check_fit_in_shape, dense, fitted_rows, path


def _check_whitening(
    use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc, mask_obs: AdRef | None, method: str
) -> None:
    check_fit_in_shape(use, out, mask_obs)
    if method not in ("zca", "pca", "cholesky"):
        raise ValueError(f"method is zca, pca or cholesky, not {method!r}")


@step(
    "anndata:add_whitening",
    reads={"adata": ["use", "mask_obs"]},
    writes={"adata": ["out", ["uns", "{out[1]}"]]},
    validate_params=_check_whitening,
)
def add_whitening(
    adata: ad.AnnData,
    *,
    use: LayerAcc | MultiAcc | GraphAcc,
    out: LayerAcc | MultiAcc | GraphAcc,
    method: str = "zca",
    mask_obs: AdRef | None = None,
    epsilon: float = 1e-8,
) -> dict[str | tuple, Any]:
    """Whiten columns using the fitted covariance.

    Decorrelated columns with unit variance, from the ``mask_obs`` rows' covariance: ``zca``, ``pca`` or
    ``cholesky``. Computed with numpy: the covariance is ``np.cov`` plus ``epsilon`` on its diagonal; ``zca`` and
    ``pca`` use its eigendecomposition (``np.linalg.eigh``), ``cholesky`` the inverse of its Cholesky factor. Every row
    is mapped to ``(x - mean) @ W``; ``uns`` keeps the method, mean, matrix ``W`` and its inverse. Fewer than 2 fitted
    rows are refused. A numpy or sparse ``use`` gives the same result.

    Takes ``use`` in memory only, a numpy array or a SciPy sparse matrix; lazy or backed is refused (read it with
    ``anndata:add_materialized``). Writes ``out`` as float32, the mean and matrices as float64.

    Parameters
    ----------
    use
        The array to whiten.
    out
        A layers or obsm field, not X; its key also names the fit in ``uns``.
    method
        ``zca``, ``pca`` or ``cholesky``.
    mask_obs
        A boolean obs column; fit on these rows only.
    epsilon
        Added to the covariance's diagonal.

    Examples
    --------
    - {step: "anndata:add_whitening", inputs: {adata: adata}, use: [obsm, pca_z], out: [obsm, state], mask_obs: [obs, is_fit]}
    - {step: "anndata:add_whitening", inputs: {adata: adata}, use: [obsm, pca], out: [obsm, pca_white], method: cholesky}
    """
    x, rows = dense(adata, use), fitted_rows(adata, mask_obs)
    fit = x[rows]
    mean = fit.mean(0)
    cov = np.cov(fit, rowvar=False) + epsilon * np.eye(x.shape[1])
    if method in ("zca", "pca"):
        vals, vecs = np.linalg.eigh(cov)
        w = vecs / np.sqrt(vals)
        if method == "zca":
            w = w @ vecs.T
    else:
        w = np.linalg.inv(np.linalg.cholesky(cov)).T
    return {
        "out": ((x - mean) @ w).astype(np.float32),
        ("uns", path(out)[1]): {"method": method, "mean": mean, "matrix": w, "inverse": np.linalg.inv(w)},
    }
