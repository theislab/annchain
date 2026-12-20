"""scanpy's transforms, fitted on selected rows.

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
from annchain_core import step
from annchain_core.fields.utils import format_field
from anndata.acc import A, AdRef, GraphAcc, LayerAcc, MultiAcc
from fast_array_utils import stats
from fast_array_utils import types as fau

from annchain._preflight import representations
from annchain._utils import (
    check_positive_int,
    field_in,
    is_backed,
    kind,
    mask,
    tuple_path,
)


def _fitted_rows(adata: ad.AnnData, mask_obs: AdRef | None) -> np.ndarray:
    rows = np.ones(adata.n_obs, bool) if mask_obs is None else mask(adata, mask_obs)
    if (n := rows.sum()) < 2:
        what = "the data has" if mask_obs is None else f"mask_obs {list(tuple_path(mask_obs))} selects"
        raise ValueError(f"{what} {n} rows; a fit needs at least 2")
    return rows


HVG_FLAVORS = ("seurat", "cell_ranger", "seurat_v3", "seurat_v3_paper")
"""scanpy's flavors of ``highly_variable_genes``."""


def _check_pca(
    use: LayerAcc | MultiAcc | GraphAcc,
    out: LayerAcc | MultiAcc | GraphAcc,
    n_comps: int,
    mask_var: AdRef | None,
    mask_obs: AdRef | None,
) -> None:
    field_in("use", use, ("layers",))  # its loadings go to varm
    field_in("out", out, ("obsm",))
    field_in("mask_obs", mask_obs, ("obs",))
    field_in("mask_var", mask_var, ("var",))
    check_positive_int("n_comps", n_comps)


def _check_hvg(use: LayerAcc, out: AdRef, n_top: int, flavor: str, mask_obs: AdRef | None, batch: AdRef | None) -> None:
    field_in("use", use, ("layers",))
    field_in("out", out, ("var",))
    field_in("mask_obs", mask_obs, ("obs",))
    field_in("batch", batch, ("obs",))
    check_positive_int("n_top", n_top)
    if flavor not in HVG_FLAVORS:
        raise ValueError(f"flavor is one of {', '.join(HVG_FLAVORS)}, not {flavor!r}")


@representations(accepts={"use": {"memory", "lazy"}}, produces={"out": "memory"})
@step(
    "scanpy:highly_variable_genes",
    reads={"adata": ["use", "mask_obs", "batch"]},
    writes={"adata": ["out"]},
    validate_params=_check_hvg,
)
def highly_variable_genes(
    adata: ad.AnnData,
    *,
    use: LayerAcc,
    out: AdRef,
    n_top: int,
    flavor: str = "seurat",
    mask_obs: AdRef | None = None,
    batch: AdRef | None = None,
) -> dict[str, np.ndarray]:
    """The ``n_top`` highly variable genes of ``use``, fitted on the ``mask_obs`` rows, as the ``var`` column ``out``.

    scanpy's ``highly_variable_genes`` with ``n_top_genes=n_top`` and ``flavor``, in memory or lazy.

    A backed ``use`` is refused. Ties at the cutoff can give more than ``n_top`` genes.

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

    Examples
    --------
    - {step: "scanpy:highly_variable_genes", inputs: {adata: adata}, use: [layers, lognorm], out: [var, hvg], n_top: 2000, mask_obs: [obs, fit]}
    - {step: "scanpy:highly_variable_genes", inputs: {adata: adata}, use: [layers, counts], out: [var, hvg], n_top: 2000, flavor: seurat_v3, batch: [obs, batch]}
    """
    import scanpy as sc

    x = adata[use]
    if is_backed(x):
        raise TypeError(f"{format_field(tuple_path(use))} is backed; load it lazy, or into memory")
    rows = _fitted_rows(adata, mask_obs)
    fit = ad.AnnData(x if rows.all() else x[np.flatnonzero(rows)])
    if batch is not None:
        fit.obs["batch"] = pd.Categorical(np.asarray(adata[batch])[rows])
        if fit.obs["batch"].isna().any():
            raise ValueError(f"batch {format_field(tuple_path(batch))} has no value in some fitted rows")
        if isinstance(
            fit.X, fau.DaskArray
        ):  # ponytail: holds the fitted rows in memory; scanpy reads lazy X 3x a batch
            fit.X = fit.X.compute()
    hvg = sc.pp.highly_variable_genes(
        fit, batch=None if batch is None else A.obs["batch"], n_top_genes=n_top, flavor=flavor, out=True
    )
    return {"out": hvg["highly_variable"].to_numpy(dtype=bool)}


@representations(produces={"out": "memory"})
@step(
    "scanpy:pca",
    reads={"adata": ["use", "mask_var", "mask_obs"]},
    writes={"adata": ["out", ["varm", "{out[1]}"], ["uns", "{out[1]}"]]},
    validate_params=_check_pca,
)
def pca(
    adata: ad.AnnData,
    *,
    use: LayerAcc | MultiAcc | GraphAcc,
    out: LayerAcc | MultiAcc | GraphAcc,
    n_comps: int = 50,
    mask_var: AdRef | None = None,
    mask_obs: AdRef | None = None,
) -> dict[str | tuple, np.ndarray | dict[str, np.ndarray]]:
    """Fit PCA on selected rows and project all rows.

    scanpy's PCA (``svd_solver="covariance_eigh"``, ``dtype="float64"``) of ``use`` over the ``mask_var`` columns,
    fitted on the ``mask_obs`` rows; every row is projected as ``(x - mean) @ loadings``.
    ``n_comps`` is capped by the number of fitted rows and of ``mask_var`` columns; fewer than 2 fitted rows, or
    no ``mask_var`` column, are refused. The loadings are zero outside ``mask_var``; ``uns`` keeps the mean (zero
    outside ``mask_var``) and the explained variance ratio. Lazy and backed ``use`` give the in-memory projection up to
    each component's sign and floating-point rounding.

    Takes ``use`` in memory, lazy, or backed. Writes the projection as float32, the loadings and the mean as float64.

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

    Examples
    --------
    - {step: "scanpy:pca", inputs: {adata: adata}, use: [layers, null], mask_var: [var, hvg], out: [obsm, pca]}
    - {step: "scanpy:pca", inputs: {adata: adata}, use: [layers, lognorm], mask_obs: [obs, is_fit], out: [obsm, pca], n_comps: 20}
    """
    import scanpy as sc

    # in memory, lazy, or backed: a slice of a backed array is read into memory
    if not isinstance(
        found := adata[use], np.ndarray | fau.CSBase | fau.DaskArray | fau.CSDataset | fau.ZarrArray | fau.H5Dataset
    ):
        raise TypeError(
            f"use {format_field(tuple_path(use))} is {kind(found)}; pca takes a numpy, scipy sparse, dask or backed array"
        )
    rows = _fitted_rows(adata, mask_obs)
    cols = np.ones(found.shape[1], bool) if mask_var is None else mask(adata, mask_var)
    if not cols.any():
        raise ValueError(f"mask_var {list(tuple_path(mask_var))} selects no columns to fit on")  # type: ignore[arg-type]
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
    return {
        "out": projection.astype(np.float32),
        ("varm", tuple_path(out)[1]): loadings,
        ("uns", tuple_path(out)[1]): {"mean": full_mean, "variance_ratio": np.asarray(ratio)},
    }
