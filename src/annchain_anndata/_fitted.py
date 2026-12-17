"""Fit transforms on selected rows.

Transforms fitted on the ``mask_obs`` rows and applied to every row. What they fitted is kept in ``uns`` under
their ``out`` key: what applying them to new rows, or mapping back, needs.
"""

from __future__ import annotations

from typing import Any

import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import scipy.sparse as sp
from annchain import step
from annchain.fields.utils import format_field
from anndata.acc import A, AdRef, GraphAcc, LayerAcc, MultiAcc
from fast_array_utils import stats
from fast_array_utils import types as fau

from annchain_anndata._fields import (
    ARRAY_SLOTS,
    HANDLER,
    check_out_fits_use,
    check_positive_int,
    field_in,
    in_memory,
    is_backed,
    kind,
    mask,
    path,
)

HVG_FLAVORS = ("seurat", "cell_ranger", "seurat_v3", "seurat_v3_paper")
"""scanpy's flavors of ``highly_variable_genes``."""
PCA_INPUTS = (np.ndarray, fau.CSBase, fau.DaskArray, fau.CSDataset, fau.ZarrArray, fau.H5Dataset)
"""What ``add_pca`` takes: in memory, lazy, or backed (a slice of a backed array is read into memory)."""


def _dense(adata: ad.AnnData, use: LayerAcc | MultiAcc | GraphAcc) -> np.ndarray:
    x = in_memory(adata[use], "use", use)
    return np.asarray(x.toarray() if isinstance(x, fau.CSBase) else x, dtype=np.float64)


def _check_fit(
    use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc, mask_obs: AdRef | None
) -> None:
    field_in("use", use, ARRAY_SLOTS)
    field_in("out", out, ("layers", "obsm"))
    if path(out) == ("layers", None):
        raise ValueError("out also names what is fitted in uns, so it is not X")
    field_in("mask_obs", mask_obs, ("obs",))


def _check_fit_in_shape(
    use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc, mask_obs: AdRef | None
) -> None:
    _check_fit(use, out, mask_obs)
    check_out_fits_use(use, out)


def _check_pca(
    use: LayerAcc | MultiAcc | GraphAcc,
    out: LayerAcc | MultiAcc | GraphAcc,
    n_comps: int,
    mask_var: AdRef | None,
    mask_obs: AdRef | None,
) -> None:
    _check_fit(use, out, mask_obs)
    field_in("mask_var", mask_var, ("var",))
    field_in("out", out, ("obsm",))
    field_in("use", use, ("layers",))  # its loadings go to varm
    check_positive_int("n_comps", n_comps)


def _rows(adata, mask_obs: AdRef | None) -> np.ndarray:
    rows = np.ones(adata.n_obs, bool) if mask_obs is None else mask(adata, mask_obs)
    if (n := rows.sum()) < 2:
        what = "the data has" if mask_obs is None else f"mask_obs {list(path(mask_obs))} selects"
        raise ValueError(f"{what} {n} rows; a fit needs at least 2")
    return rows


def _check_hvg(use: LayerAcc, out: AdRef, n_top: int, flavor: str, mask_obs: AdRef | None, batch: AdRef | None) -> None:
    field_in("use", use, ("layers",))
    field_in("out", out, ("var",))
    field_in("mask_obs", mask_obs, ("obs",))
    field_in("batch", batch, ("obs",))
    check_positive_int("n_top", n_top)
    if flavor not in HVG_FLAVORS:
        raise ValueError(f"flavor is one of {', '.join(HVG_FLAVORS)}, not {flavor!r}")


@step(
    "anndata:add_hvg",
    reads={"adata": ["use", "mask_obs", "batch"]},
    writes={"adata": ["out"]},
    validate_params=_check_hvg,
)
def add_hvg(
    adata: ad.AnnData,
    *,
    use: LayerAcc,
    out: AdRef,
    n_top: int,
    flavor: str = "seurat",
    mask_obs: AdRef | None = None,
    batch: AdRef | None = None,
):
    """The ``n_top`` highly variable genes of ``use``, fitted on the ``mask_obs`` rows, as the ``var`` column ``out``.

    scanpy's ``highly_variable_genes`` with ``n_top_genes=n_top`` and ``flavor``, in memory or lazy.

    Parameters
    ----------
    use
        X or a layer.
    out
        The boolean ``var`` column of the highly variable genes.
    n_top
        How many genes.
    flavor
        scanpy's flavor: ``seurat`` and ``cell_ranger`` take log-normalized data, ``seurat_v3`` counts (and
        scikit-misc).
    mask_obs
        A boolean ``obs`` column: fit on these rows only. Without it, every row.
    batch
        An ``obs`` column with a value in every fitted row: genes are ranked within each batch and merged, as scanpy
        does.

    Notes
    -----
    A backed ``use`` is refused. scanpy gets only the fitted rows of ``use`` and the batch, so ``adata`` is not
    changed. With ``batch``, a lazy ``use``'s fitted rows are read into memory once: scanpy would read them three
    times per batch. Ties at the cutoff can give more than ``n_top`` genes.

    Examples
    --------
    - {step: "anndata:add_hvg", inputs: {adata: adata}, use: [layers, lognorm], out: [var, hvg], n_top: 2000, mask_obs: [obs, fit]}
    - {step: "anndata:add_hvg", inputs: {adata: adata}, use: [layers, counts], out: [var, hvg], n_top: 2000, flavor: seurat_v3, batch: [obs, batch]}
    """
    import scanpy as sc

    x: Any = adata[use]
    if is_backed(x):
        raise TypeError(f"{format_field(path(use))} is backed; load it lazy, or into memory")
    rows = _rows(adata, mask_obs)
    fit = ad.AnnData(x if rows.all() else x[np.flatnonzero(rows)])
    if batch is not None:
        fit.obs["batch"] = pd.Categorical(np.asarray(adata[batch])[rows])
        if fit.obs["batch"].isna().any():
            raise ValueError(f"batch {format_field(path(batch))} has no value in some fitted rows")
        if isinstance(
            fit.X, fau.DaskArray
        ):  # ponytail: holds the fitted rows in memory; scanpy reads lazy X 3x a batch
            fit.X = fit.X.compute()
    hvg = sc.pp.highly_variable_genes(
        fit, batch=None if batch is None else A.obs["batch"], n_top_genes=n_top, flavor=flavor, out=True
    )
    HANDLER.put(adata, out, hvg["highly_variable"].to_numpy(dtype=bool))


@step(
    "anndata:add_pca",
    reads={"adata": ["use", "mask_var", "mask_obs"]},
    writes={"adata": ["out", ["varm", "{out[1]}"], ["uns", "{out[1]}"]]},
    validate_params=_check_pca,
)
def add_pca(
    adata: ad.AnnData,
    *,
    use: LayerAcc | MultiAcc | GraphAcc,
    out: LayerAcc | MultiAcc | GraphAcc,
    n_comps: int = 50,
    mask_var: AdRef | None = None,
    mask_obs: AdRef | None = None,
):
    """Fit PCA on selected rows and project all rows.

    scanpy's PCA (``svd_solver="covariance_eigh"``, ``dtype="float64"``) of ``use`` over the ``mask_var`` columns,
    fitted on the ``mask_obs`` rows; every row is projected as ``(x - mean) @ loadings``, without densifying a sparse
    ``x``. ``n_comps`` is capped by the number of fitted rows and of ``mask_var`` columns; fewer than 2 fitted rows, or
    no ``mask_var`` column, are refused. The loadings are zero outside ``mask_var``; ``uns`` keeps the mean (zero
    outside ``mask_var``) and the explained variance ratio. Lazy and backed ``use`` give the in-memory projection up to
    each component's sign and floating-point rounding.

    Parameters
    ----------
    use
        X or a layer: the array to fit on and project.
    out
        The obsm field for the projection; its key also names the loadings in ``varm`` and the fit in ``uns``.
    n_comps
        The number of components.
    mask_var
        A boolean var column; fit on these columns only.
    mask_obs
        A boolean obs column; fit on these rows only.

    Notes
    -----
    Takes ``use`` in memory, lazy, or backed. Computes in float64, on a float64 copy of ``use`` (of each block, for a
    dask array). A sparse ``use`` stays sparse. Dask arrays are read in blocks of whole rows of dask's
    ``array.chunk-size`` (128 MiB by default) per worker. Dask CSC blocks and an AnnData sparse dataset handle are
    loaded into memory for the selected columns. Writes the projection as float32, the loadings and the mean as float64.

    Examples
    --------
    - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_var: [var, hvg], out: [obsm, pca]}
    - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, lognorm], mask_obs: [obs, is_fit], out: [obsm, pca], n_comps: 20}
    """
    import scanpy as sc

    if not isinstance(found := adata[use], PCA_INPUTS):
        raise TypeError(
            f"use {format_field(path(use))} is {kind(found)}; add_pca takes a numpy, scipy sparse, dask or backed array"
        )
    rows = _rows(adata, mask_obs)
    cols = np.ones(found.shape[1], bool) if mask_var is None else mask(adata, mask_var)
    if not cols.any():
        raise ValueError(f"mask_var {list(path(mask_var))} selects no columns to fit on")  # type: ignore[arg-type]
    # numpy, sparse or dask: a backed slice is read. Any: anndata and zarr type a slice as maybe a scalar
    x: Any = found[:, cols]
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
    mean = np.asarray(stats.mean(fit, axis=0, dtype=np.float64)).ravel()
    ct = components.T

    def project(block):  # (x - mean) @ C, without densifying a sparse x
        return np.asarray(block @ ct) - mean @ ct

    if isinstance(x, fau.DaskArray):
        projection = da.map_blocks(
            project,
            x,
            dtype=np.float64,
            chunks=(x.chunks[0], (ct.shape[1],)),
            meta=np.empty((0, 0)),
        ).compute()
    else:
        projection = project(x)
    loadings = np.zeros((cols.size, len(components)))
    loadings[cols] = ct
    full_mean = np.zeros(cols.size)
    full_mean[cols] = mean
    HANDLER.put(adata, out, projection.astype(np.float32))
    HANDLER.put(adata, ("varm", path(out)[1]), loadings)
    HANDLER.put(adata, ("uns", path(out)[1]), {"mean": full_mean, "variance_ratio": np.asarray(ratio)})


@step(
    "anndata:add_zscore",
    reads={"adata": ["use", "mask_obs"]},
    writes={"adata": ["out", ["uns", "{out[1]}"]]},
    validate_params=_check_fit_in_shape,
)
def add_zscore(
    adata: ad.AnnData,
    *,
    use: LayerAcc | MultiAcc | GraphAcc,
    out: LayerAcc | MultiAcc | GraphAcc,
    mask_obs: AdRef | None = None,
):
    """``(x - mean) / std`` per column, fitted on the ``mask_obs`` rows.

    scikit-learn's ``StandardScaler`` (population std), fitted on the ``mask_obs`` rows and applied to every row; a
    constant column keeps a scale of 1, and fewer than 2 fitted rows are refused. ``uns`` keeps the mean and std, what
    ``StandardScaler.inverse_transform`` needs. A numpy or sparse ``use`` gives the same result.

    Parameters
    ----------
    use
        The array to scale.
    out
        A layers or obsm field, not X; its key also names the fit in ``uns``.
    mask_obs
        A boolean obs column; fit on these rows only.

    Notes
    -----
    Takes ``use`` in memory only, a numpy array or a SciPy sparse matrix; lazy or backed is refused (read it with
    ``anndata:add_materialized``). Densifies ``use`` into a float64 copy. Writes ``out`` as float32, the mean and std
    as float64.

    Examples
    --------
    - {step: "anndata:add_zscore", inputs: {adata: adata}, use: [obsm, pca], out: [obsm, pca_z], mask_obs: [obs, is_fit]}
    - {step: "anndata:add_zscore", inputs: {adata: adata}, use: [layers, lognorm], out: [layers, scaled]}
    """
    from sklearn.preprocessing import StandardScaler

    x, rows = _dense(adata, use), _rows(adata, mask_obs)
    scaler = StandardScaler().fit(x[rows])
    HANDLER.put(adata, out, scaler.transform(x).astype(np.float32))
    HANDLER.put(adata, ("uns", path(out)[1]), {"mean": scaler.mean_, "std": scaler.scale_})


def _check_whitening(
    use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc, mask_obs: AdRef | None, method: str
) -> None:
    _check_fit_in_shape(use, out, mask_obs)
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
):
    """Whiten columns using the fitted covariance.

    Decorrelated columns with unit variance, from the ``mask_obs`` rows' covariance: ``zca``, ``pca`` or
    ``cholesky``. Computed with numpy: the covariance is ``np.cov`` plus ``epsilon`` on its diagonal; ``zca`` and
    ``pca`` use its eigendecomposition (``np.linalg.eigh``), ``cholesky`` the inverse of its Cholesky factor. Every row
    is mapped to ``(x - mean) @ W``; ``uns`` keeps the method, mean, matrix ``W`` and its inverse. Fewer than 2 fitted
    rows are refused. A numpy or sparse ``use`` gives the same result.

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

    Notes
    -----
    Takes ``use`` in memory only, a numpy array or a SciPy sparse matrix; lazy or backed is refused (read it with
    ``anndata:add_materialized``). Densifies ``use`` into a float64 copy and computes a columns-by-columns covariance.
    Writes ``out`` as float32, the mean and matrices as float64.

    Examples
    --------
    - {step: "anndata:add_whitening", inputs: {adata: adata}, use: [obsm, pca_z], out: [obsm, state], mask_obs: [obs, is_fit]}
    - {step: "anndata:add_whitening", inputs: {adata: adata}, use: [obsm, pca], out: [obsm, pca_white], method: cholesky}
    """
    x, rows = _dense(adata, use), _rows(adata, mask_obs)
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
    HANDLER.put(adata, out, ((x - mean) @ w).astype(np.float32))
    HANDLER.put(
        adata, ("uns", path(out)[1]), {"method": method, "mean": mean, "matrix": w, "inverse": np.linalg.inv(w)}
    )
