"""squidpy's steps, installed with ``annchain-anndata[squidpy]``: squidpy is imported when a step runs."""

from __future__ import annotations

import importlib.util
import math
import numbers

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from annchain import step
from annchain.fields.utils import format_field
from anndata.acc import AdRef, MultiAcc
from fast_array_utils import types as fau

from annchain_anndata._fields import HANDLER, field_in, kind, mask, path


def _check_spatial_neighbors(use: MultiAcc, library: list[AdRef], mask_obs: AdRef | None) -> None:
    field_in("use", use, ("obsm",))
    field_in("mask_obs", mask_obs, ("obs",))
    paths = [path(f) for f in library]
    if len(outside := [format_field(p) for p in paths if len(p) != 2 or p[0] != "obs"]) > 0:
        raise ValueError(f"library names obs columns, got {', '.join(outside)}")
    if len(set(paths)) < len(paths):
        raise ValueError(f"library repeats a column: {[list(p) for p in paths]}")
    if importlib.util.find_spec("squidpy") is None:
        raise ImportError("squidpy's steps need squidpy: pip install 'annchain-anndata[squidpy]'")


def _check_delaunay(use: MultiAcc, library: list[AdRef], mask_obs: AdRef | None, radius: float | None) -> None:
    if radius is not None and (
        isinstance(radius, bool) or not isinstance(radius, numbers.Real) or not math.isfinite(radius) or radius <= 0
    ):
        raise ValueError(f"radius is a positive number, got {radius!r}")
    _check_spatial_neighbors(use, library, mask_obs)


def _check_radius(use: MultiAcc, library: list[AdRef], mask_obs: AdRef | None, radius: float) -> None:
    if radius is None:
        raise ValueError("radius is a positive number, got None")
    _check_spatial_neighbors(use, library, mask_obs)


def _cells(
    adata: ad.AnnData, use: MultiAcc, library: list[AdRef], mask_obs: AdRef | None
) -> tuple[np.ndarray, ad.AnnData]:
    """The rows to connect, and their coordinates and library codes."""
    coords = adata[use]
    if not (
        isinstance(coords, np.ndarray | fau.ZarrArray)
        or (isinstance(coords, fau.DaskArray) and isinstance(coords._meta, np.ndarray))
    ):
        raise TypeError(f"{format_field(path(use))} is {kind(coords)}; spatial neighbours take dense coordinates")
    keep = np.ones(adata.n_obs, dtype=bool) if mask_obs is None else mask(adata, mask_obs)
    library_values: pd.DataFrame = adata.obs[[path(f)[1] for f in library]]  # type: ignore[assignment]  # in memory
    rows = np.flatnonzero(keep & ~library_values.isna().any(axis=1).to_numpy())
    codes = np.zeros(rows.size, dtype=int)
    if len(library) > 0:
        codes = library_values.iloc[rows].groupby(list(library_values.columns), observed=True).ngroup().to_numpy()
    obs = pd.DataFrame({"library": pd.Categorical(codes)}, index=rows.astype(str))
    return rows, ad.AnnData(obs=obs, obsm={"spatial": np.asarray(coords)[rows]})


def _neighbors(
    adata: ad.AnnData, use: MultiAcc, library: list[AdRef], mask_obs: AdRef | None, key: str, method: str, **kwargs
) -> None:
    """Puts ``squidpy.gr.{method}``'s graphs as ``[obsp, {key}_*]``, empty with no row to connect."""
    import squidpy as sq

    rows, cells = _cells(adata, use, library, mask_obs)
    graphs = None if rows.size == 0 else getattr(sq.gr, method)(cells, library_key="library", copy=True, **kwargs)
    for name, dtype in (("connectivities", np.float32), ("distances", np.float64)):  # squidpy's dtypes
        if graphs is None:
            graph = sp.csr_matrix((adata.n_obs, adata.n_obs), dtype=dtype)
        else:
            m = sp.coo_matrix(getattr(graphs, name))
            graph = sp.csr_matrix((m.data, (rows[m.row], rows[m.col])), shape=(adata.n_obs, adata.n_obs))
        HANDLER.put(adata, ("obsp", f"{key}_{name}"), graph)


@step(
    "squidpy:add_spatial_neighbors_knn",
    reads={"adata": ["use", "library", "mask_obs"]},
    writes={"adata": [["obsp", "{key}_connectivities"], ["obsp", "{key}_distances"]]},
    validate_params=_check_spatial_neighbors,
)
def add_spatial_neighbors_knn(
    adata: ad.AnnData,
    *,
    use: MultiAcc,
    n_neighs: int = 6,
    key: str = "spatial",
    library: list[AdRef] = [],  # noqa: B006
    mask_obs: AdRef | None = None,
) -> None:
    """The ``n_neighs`` nearest neighbours of each cell, within its library.

    squidpy's ``gr.spatial_neighbors_knn``. Each library needs more than ``n_neighs`` cells; squidpy says so otherwise.

    Parameters
    ----------
    n_neighs
        The neighbours to connect each cell to.
    use
        The coordinates, an obsm field.
    key
        The prefix of the two obsp fields written: ``{key}_connectivities`` and ``{key}_distances``.
    library
        obs columns; a library is the rows sharing one combination of their values (every row, without ``library``),
        and no edge joins two libraries.
    mask_obs
        A boolean obs column: only these rows are connected. Rows outside it, or with a ``library`` value missing, get
        no neighbours.

    Notes
    -----
    The coordinates are dense: numpy, a zarr array, or dask of numpy blocks. The rows to connect are read into memory
    whole, so the result is the same for each. Both graphs are built in memory and written as CSR matrices of every
    row, connectivities as float32 and distances as float64, as squidpy makes them.

    Examples
    --------
    - {step: "squidpy:add_spatial_neighbors_knn", inputs: {adata: adata}, use: [obsm, spatial], n_neighs: 10}
    - step: "squidpy:add_spatial_neighbors_knn"
      inputs: {adata: adata}
      use: [obsm, spatial]
      library: [[obs, sample], [obs, fov]]
      mask_obs: [obs, expressed]
      key: knn
    """
    _neighbors(adata, use, library, mask_obs, key, "spatial_neighbors_knn", n_neighs=n_neighs)


@step(
    "squidpy:add_spatial_neighbors_radius",
    reads={"adata": ["use", "library", "mask_obs"]},
    writes={"adata": [["obsp", "{key}_connectivities"], ["obsp", "{key}_distances"]]},
    validate_params=_check_radius,
)
def add_spatial_neighbors_radius(
    adata: ad.AnnData,
    *,
    use: MultiAcc,
    radius: float,
    key: str = "spatial",
    library: list[AdRef] = [],  # noqa: B006
    mask_obs: AdRef | None = None,
) -> None:
    """Every neighbour within ``radius`` of each cell, within its library.

    squidpy's ``gr.spatial_neighbors_radius``, with ``radius`` in the coordinates' units.

    Parameters
    ----------
    radius
        The distance within which cells are connected.
    use
        The coordinates, an obsm field.
    key
        The prefix of the two obsp fields written: ``{key}_connectivities`` and ``{key}_distances``.
    library
        obs columns; a library is the rows sharing one combination of their values (every row, without ``library``),
        and no edge joins two libraries.
    mask_obs
        A boolean obs column: only these rows are connected. Rows outside it, or with a ``library`` value missing, get
        no neighbours.

    Notes
    -----
    The coordinates are dense: numpy, a zarr array, or dask of numpy blocks. The rows to connect are read into memory
    whole, so the result is the same for each. Both graphs are built in memory and written as CSR matrices of every
    row, connectivities as float32 and distances as float64, as squidpy makes them.

    Examples
    --------
    - {step: "squidpy:add_spatial_neighbors_radius", inputs: {adata: adata}, use: [obsm, spatial], radius: 50}
    - step: "squidpy:add_spatial_neighbors_radius"
      inputs: {adata: adata}
      use: [obsm, spatial]
      radius: 50
      library: [[obs, fov]]
      key: within_50
    """
    _neighbors(adata, use, library, mask_obs, key, "spatial_neighbors_radius", radius=float(radius))


@step(
    "squidpy:add_spatial_neighbors_delaunay",
    reads={"adata": ["use", "library", "mask_obs"]},
    writes={"adata": [["obsp", "{key}_connectivities"], ["obsp", "{key}_distances"]]},
    validate_params=_check_delaunay,
)
def add_spatial_neighbors_delaunay(
    adata: ad.AnnData,
    *,
    use: MultiAcc,
    radius: float | None = None,
    key: str = "spatial",
    library: list[AdRef] = [],  # noqa: B006
    mask_obs: AdRef | None = None,
) -> None:
    """The Delaunay triangulation's neighbours of each cell, within its library.

    squidpy's ``gr.spatial_neighbors_delaunay``. Each library needs cells that span the coordinates' dimensions (in
    2D, not all on a line); Qhull says so otherwise.

    Parameters
    ----------
    radius
        Edges longer than this are dropped; without it, every edge is kept.
    use
        The coordinates, an obsm field.
    key
        The prefix of the two obsp fields written: ``{key}_connectivities`` and ``{key}_distances``.
    library
        obs columns; a library is the rows sharing one combination of their values (every row, without ``library``),
        and no edge joins two libraries.
    mask_obs
        A boolean obs column: only these rows are connected. Rows outside it, or with a ``library`` value missing, get
        no neighbours.

    Notes
    -----
    The coordinates are dense: numpy, a zarr array, or dask of numpy blocks. The rows to connect are read into memory
    whole, so the result is the same for each. Both graphs are built in memory and written as CSR matrices of every
    row, connectivities as float32 and distances as float64, as squidpy makes them.

    Examples
    --------
    - {step: "squidpy:add_spatial_neighbors_delaunay", inputs: {adata: adata}, use: [obsm, spatial]}
    - step: "squidpy:add_spatial_neighbors_delaunay"
      inputs: {adata: adata}
      use: [obsm, spatial]
      radius: 100
      library: [[obs, fov]]
      key: delaunay
    """
    _neighbors(
        adata,
        use,
        library,
        mask_obs,
        key,
        "spatial_neighbors_delaunay",
        radius=None if radius is None else float(radius),
    )
