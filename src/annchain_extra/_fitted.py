"""Fit transforms on selected rows.

Transforms fitted on the ``mask_obs`` rows and applied to every row. What they fitted is kept in ``uns`` under
their ``out`` key: what applying them to new rows, or mapping back, needs.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp
from annchain import implementation, step
from annchain.fields import Field
from fast_array_utils import types as fau

from annchain_extra._fields import HANDLER, get, mask, one

# ponytail: dense, in memory; stream a covariance (as cf-train's pca.py) for data that does not fit


def _dense(adata, use: Field) -> np.ndarray:
    x = get(adata, use)
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float64)


def _check_fit(p) -> None:
    one(p, "use", "out", "mask_obs", "mask_var")
    if p["out"][0] not in ("layers", "obsm"):
        raise ValueError(f"out is a layers or obsm field (a row per cell), got {list(p['out'])}")
    if p["out"] == ("layers", None):
        raise ValueError("out also names what is fitted in uns, so it is not X")
    for name, axis in (("mask_obs", "obs"), ("mask_var", "var")):
        if p.get(name) is not None and p[name][0] != axis:
            raise ValueError(f"{name} is a {axis} field, got {list(p[name])}")


def _check_pca(p) -> None:
    _check_fit(p)
    if p["out"][0] != "obsm":
        raise ValueError(f"out is an obsm field, got {list(p['out'])}")
    if p["use"][0] != "layers":
        raise ValueError(f"use is X or a layer (its loadings go to varm), got {list(p['use'])}")
    if p["n_comps"] <= 0:
        raise ValueError(f"n_comps is positive, got {p['n_comps']}")


def _rows(adata, mask_obs: Field | None) -> np.ndarray:
    rows = np.ones(adata.n_obs, bool) if mask_obs is None else mask(adata, mask_obs)
    if (n := rows.sum()) < 2:
        what = "the data has" if mask_obs is None else f"mask_obs {list(mask_obs)} selects"
        raise ValueError(f"{what} {n} rows; a fit needs at least 2")
    return rows


@step(
    "anndata:add_pca",
    default="scanpy",
    reads={"adata": ["use", "mask_var", "mask_obs"]},
    writes={"adata": ["out", ["varm", "{out[1]}"], ["uns", "{out[1]}"]]},
    check=_check_pca,
)
def add_pca(
    adata: ad.AnnData,
    *,
    use: Field,
    out: Field,
    n_comps: int = 50,
    mask_var: Field | None = None,
    mask_obs: Field | None = None,
):
    """Fit PCA on selected rows and project all rows.

    scanpy's PCA (``svd_solver="covariance_eigh"``) of ``use`` over the ``mask_var`` columns, fitted on the
    ``mask_obs`` rows; every row is projected. Writes the projection to ``out`` (an obsm field), the loadings to
    ``varm`` (zero outside ``mask_var``) and the mean and explained variance ratio to ``uns``. Computes in float64 (a
    float64 copy of ``use`` in memory). A sparse ``use`` stays sparse. Dask arrays are read in blocks of whole rows
    of dask's ``array.chunk-size`` (128 MiB by default) per worker. Dask CSC blocks and an AnnData sparse dataset
    handle are loaded into memory for the selected columns.
    """


@implementation(
    add_pca,
    name="scanpy",
    accepts={
        "adata": {
            "use": (
                "annchain:numpy",
                "annchain:scipy-csr",
                "annchain:scipy-csc",
                "annchain:dask-numpy",
                "annchain:dask-scipy-csr",
                "annchain:dask-scipy-csc",
                "anndata:csr-dataset",
                "anndata:csc-dataset",
            )
        }
    },
    produces={"adata": {"out": "annchain:numpy"}},
)
def _add_pca(adata, *, use, out, n_comps, mask_var, mask_obs):
    import scanpy as sc
    from fast_array_utils.stats import mean as col_mean

    x, rows = get(adata, use), _rows(adata, mask_obs)
    cols = np.ones(x.shape[1], bool) if mask_var is None else mask(adata, mask_var)
    if not cols.any():
        raise ValueError(f"mask_var {list(mask_var)} selects no columns to fit on")  # type: ignore[arg-type]
    x = x[:, cols]
    if isinstance(x, fau.DaskArray):  # lazy: scanpy's dask PCA takes dense or CSR blocks of whole rows
        if isinstance(x._meta, fau.csc_matrix | fau.csc_array):  # blocks of columns, each spanning every row: load once
            x = sp.csr_matrix(x.compute())
        else:  # blocks of whole rows, of dask's array.chunk-size each, whatever the stored chunks
            x = x.rechunk({0: "auto", 1: -1})
    x = x.astype(np.float64)  # scanpy computes in the data's dtype; float32 loses digits in the covariance
    fit = x if rows.all() else x[rows]
    _, components, ratio, _ = sc.pp.pca(
        fit,
        n_comps=min(n_comps, *fit.shape),
        svd_solver="covariance_eigh",
        return_info=True,
        dtype="float64",
    )
    mean = np.asarray(col_mean(fit, axis=0, dtype=np.float64)).ravel()
    ct = components.T

    def project(block):  # (x - mean) @ C, without densifying a sparse x
        return np.asarray(block @ ct) - mean @ ct

    if isinstance(x, fau.DaskArray):
        projection = x.map_blocks(
            project,
            dtype=np.float64,
            chunks=(x.chunks[0], (ct.shape[1],)),
            meta=np.empty((0, 0)),
        ).compute()
    else:
        projection = project(x)
    loadings = np.zeros((cols.size, len(components)))
    loadings[cols] = components.T
    full_mean = np.zeros(cols.size)
    full_mean[cols] = mean
    HANDLER.put(adata, out, projection.astype(np.float32))
    HANDLER.put(adata, ("varm", out[1]), loadings)
    HANDLER.put(adata, ("uns", out[1]), {"mean": full_mean, "variance_ratio": np.asarray(ratio)})


@step(
    "anndata:add_zscore",
    default="sklearn",
    reads={"adata": ["use", "mask_obs"]},
    writes={"adata": ["out", ["uns", "{out[1]}"]]},
    check=_check_fit,
)
def add_zscore(adata: ad.AnnData, *, use: Field, out: Field, mask_obs: Field | None = None):
    """``(x - mean) / std`` per column, fitted on the ``mask_obs`` rows.

    scikit-learn's ``StandardScaler``; a constant column keeps a scale of 1. ``uns`` keeps the mean and std, what
    ``StandardScaler.inverse_transform`` needs. Densifies ``use``.
    """


@implementation(
    add_zscore,
    name="sklearn",
    accepts={"adata": {"use": ("annchain:numpy", "annchain:scipy-csr", "annchain:scipy-csc")}},
    produces={"adata": {"out": "annchain:numpy"}},
)
def _add_zscore(adata, *, use, out, mask_obs):
    from sklearn.preprocessing import StandardScaler

    x, rows = _dense(adata, use), _rows(adata, mask_obs)
    scaler = StandardScaler().fit(x[rows])
    HANDLER.put(adata, out, scaler.transform(x).astype(np.float32))
    HANDLER.put(adata, ("uns", out[1]), {"mean": scaler.mean_, "std": scaler.scale_})


def _check_whitening(p) -> None:
    _check_fit(p)
    if p["method"] not in ("zca", "pca", "cholesky"):
        raise ValueError(f"method is zca, pca or cholesky, not {p['method']!r}")


@step(
    "anndata:add_whitening",
    default="numpy",
    reads={"adata": ["use", "mask_obs"]},
    writes={"adata": ["out", ["uns", "{out[1]}"]]},
    check=_check_whitening,
)
def add_whitening(
    adata: ad.AnnData,
    *,
    use: Field,
    out: Field,
    method: str = "zca",
    mask_obs: Field | None = None,
    epsilon: float = 1e-8,
):
    """Whiten columns using the fitted covariance.

    Decorrelated columns with unit variance, from the ``mask_obs`` rows' covariance: ``zca``, ``pca`` or
    ``cholesky``. ``uns`` keeps the method, mean, matrix ``W`` (``(x - mean) @ W``) and its inverse.
    """


@implementation(
    add_whitening,
    name="numpy",
    accepts={"adata": {"use": ("annchain:numpy", "annchain:scipy-csr", "annchain:scipy-csc")}},
    produces={"adata": {"out": "annchain:numpy"}},
)
def _add_whitening(adata, *, use, out, method, mask_obs, epsilon):
    x, rows = _dense(adata, use), _rows(adata, mask_obs)
    mean = x[rows].mean(0)
    cov = np.cov(x[rows], rowvar=False) + epsilon * np.eye(x.shape[1])
    if method in ("zca", "pca"):
        vals, vecs = np.linalg.eigh(cov)
        w = vecs / np.sqrt(vals)
        w = w @ vecs.T if method == "zca" else w
    else:
        w = np.linalg.inv(np.linalg.cholesky(cov)).T
    HANDLER.put(adata, out, ((x - mean) @ w).astype(np.float32))
    HANDLER.put(
        adata,
        ("uns", out[1]),
        {"method": method, "mean": mean, "matrix": w, "inverse": np.linalg.inv(w)},
    )
