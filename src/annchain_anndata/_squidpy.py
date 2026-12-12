"""squidpy's steps, installed with ``annchain-anndata[squidpy]``: squidpy is imported when a step runs."""

from __future__ import annotations

import importlib.util
import math
import numbers
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from annchain import step
from annchain.fields import Field
from annchain.fields.utils import format_field
from fast_array_utils import types as fau
from scipy.spatial import QhullError

from annchain_anndata._fields import HANDLER, field_in, mask, ref

READS = {"adata": ["use", "library", "mask_obs"]}
WRITES = {"adata": [["obsp", "{key}_connectivities"], ["obsp", "{key}_distances"]]}


def _check_spatial_neighbors(p) -> None:
    field_in(p, "use", ("obsm",))
    field_in(p, "mask_obs", ("obs",))
    if len(outside := [format_field(f) for f in p["library"] if len(f) != 2 or f[0] != "obs"]) > 0:
        raise ValueError(f"library names obs columns, got {', '.join(outside)}")
    if len(set(p["library"])) < len(p["library"]):
        raise ValueError(f"library repeats a column: {[list(f) for f in p['library']]}")
    radius = p.get("radius")
    if radius is not None and (
        isinstance(radius, bool) or not isinstance(radius, numbers.Real) or not math.isfinite(radius) or radius <= 0
    ):
        raise ValueError(f"radius is a positive number, got {radius!r}")
    n = p.get("n_neighs", 1)
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
        raise ValueError(f"n_neighs is a positive integer, got {n!r}")
    if importlib.util.find_spec("squidpy") is None:
        raise ImportError("squidpy's steps need squidpy: pip install 'annchain-anndata[squidpy]'")


def _coordinates(p, inputs) -> None:
    """``use`` is dense coordinates: a numpy, zarr or dask array of numpy blocks."""
    x = inputs["adata"].get(p["use"])
    dense = isinstance(x, np.ndarray | fau.ZarrArray) or (
        isinstance(x, fau.DaskArray) and isinstance(x._meta, np.ndarray)
    )
    if x is not None and not dense:
        raise TypeError(f"{format_field(p['use'])} is a {type(x).__name__}; spatial neighbours take dense coordinates")


def _cells(
    adata: ad.AnnData, use: Field, library: list[Field], mask_obs: Field | None
) -> tuple[np.ndarray, np.ndarray, ad.AnnData]:
    """The rows to connect, a code per combination of their ``library`` values, and an AnnData of their coordinates.

    The rows are those in ``mask_obs`` with every ``library`` value; the AnnData has their codes as ``obs["library"]``.
    """
    keep = np.ones(adata.n_obs, dtype=bool) if mask_obs is None else mask(adata, mask_obs)
    columns: pd.DataFrame = adata.obs[[f[1] for f in library]]  # type: ignore[assignment]  # in memory
    rows = np.flatnonzero(keep & ~columns.isna().any(axis=1).to_numpy())
    codes = np.zeros(rows.size, dtype=int)
    if len(library) > 0:
        codes = columns.iloc[rows].groupby(list(columns.columns), observed=True).ngroup().to_numpy()
    obs = pd.DataFrame({"library": pd.Categorical(codes)}, index=rows.astype(str))
    return rows, codes, ad.AnnData(obs=obs, obsm={"spatial": np.asarray(adata[ref(use)])[rows]})


def _put(adata: ad.AnnData, key: str, rows: np.ndarray, graphs: Any) -> None:
    """``graphs``' connectivities and distances among ``rows`` as ``[obsp, {key}_*]``; empty if ``graphs`` is None."""
    for kind in ("connectivities", "distances"):
        m = sp.coo_matrix((0, 0) if graphs is None else getattr(graphs, kind))
        graph = sp.csr_matrix((m.data, (rows[m.row], rows[m.col])), shape=(adata.n_obs, adata.n_obs))
        HANDLER.put(adata, ("obsp", f"{key}_{kind}"), graph)


@step(
    "squidpy:add_spatial_neighbors_knn",
    reads=READS,
    writes=WRITES,
    validate_params=_check_spatial_neighbors,
    check=_coordinates,
)
def add_spatial_neighbors_knn(
    adata: ad.AnnData,
    *,
    use: Field,
    n_neighs: int = 6,
    key: str = "spatial",
    library: list[Field] = [],  # noqa: B006
    mask_obs: Field | None = None,
) -> None:
    """The ``n_neighs`` nearest neighbours; each library needs more than ``n_neighs`` cells."""
    import squidpy as sq

    rows, codes, cells = _cells(adata, use, library, mask_obs)
    if rows.size > 0 and (smallest := int(np.bincount(codes).min())) <= n_neighs:
        raise ValueError(
            f"a library has {smallest} cells to connect; kNN with n_neighs={n_neighs} needs at least {n_neighs + 1}"
        )
    graphs = None
    if rows.size > 0:
        graphs = sq.gr.spatial_neighbors_knn(cells, library_key="library", copy=True, n_neighs=n_neighs)
    _put(adata, key, rows, graphs)


@step(
    "squidpy:add_spatial_neighbors_radius",
    reads=READS,
    writes=WRITES,
    validate_params=_check_spatial_neighbors,
    check=_coordinates,
)
def add_spatial_neighbors_radius(
    adata: ad.AnnData,
    *,
    use: Field,
    radius: float,
    key: str = "spatial",
    library: list[Field] = [],  # noqa: B006
    mask_obs: Field | None = None,
) -> None:
    """Every neighbour within ``radius``."""
    import squidpy as sq

    rows, _, cells = _cells(adata, use, library, mask_obs)
    graphs = None
    if rows.size > 0:
        graphs = sq.gr.spatial_neighbors_radius(cells, library_key="library", copy=True, radius=radius)
    _put(adata, key, rows, graphs)


@step(
    "squidpy:add_spatial_neighbors_delaunay",
    reads=READS,
    writes=WRITES,
    validate_params=_check_spatial_neighbors,
    check=_coordinates,
)
def add_spatial_neighbors_delaunay(
    adata: ad.AnnData,
    *,
    use: Field,
    radius: float | None = None,
    key: str = "spatial",
    library: list[Field] = [],  # noqa: B006
    mask_obs: Field | None = None,
) -> None:
    """Delaunay neighbours, edges longer than ``radius`` dropped if it is given.

    Each library needs cells that span the coordinates' dimensions (in 2D, not all on a line).
    """
    import squidpy as sq

    rows, codes, cells = _cells(adata, use, library, mask_obs)
    graphs = None
    try:
        if rows.size > 0:
            graphs = sq.gr.spatial_neighbors_delaunay(cells, library_key="library", copy=True, radius=radius)
    except QhullError as err:  # a library's cells on a line or a point, or fewer than dims + 1 of them
        coords = np.asarray(cells.obsm["spatial"])
        dims = coords.shape[1]
        flat = (c for c in np.unique(codes) if np.linalg.matrix_rank(coords[codes == c] - coords[codes == c][0]) < dims)
        if (c := next(flat, None)) is None:
            raise
        columns: pd.DataFrame = adata.obs[[f[1] for f in library]]  # type: ignore[assignment]  # in memory
        values = columns.iloc[rows[codes == c][0]].tolist()
        where = f" of library {values}" if len(library) > 0 else ""
        raise ValueError(f"Delaunay needs cells that span {dims} dimensions; the cells{where} do not") from err
    _put(adata, key, rows, graphs)
