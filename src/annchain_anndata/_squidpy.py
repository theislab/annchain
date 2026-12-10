"""squidpy's steps, installed with ``annchain-anndata[squidpy]``: squidpy is imported when a step runs."""

from __future__ import annotations

import importlib.util
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from annchain import implementation, step
from annchain.fields import Field
from annchain.fields.utils import format_field

from annchain_anndata._fields import HANDLER, field_in, mask, ref


def _check_spatial_neighbors(p) -> None:
    field_in(p, "use", ("obsm",))
    field_in(p, "mask_obs", ("obs",))
    if len(outside := [format_field(f) for f in p["library"] if len(f) != 2 or f[0] != "obs"]) > 0:
        raise ValueError(f"library names obs columns, got {', '.join(outside)}")
    if p["radius"] is not None and p["radius"] <= 0:
        raise ValueError(f"radius is positive, got {p['radius']}")
    if p["n_neighs"] < 1:
        raise ValueError(f"n_neighs is at least 1, got {p['n_neighs']}")
    if importlib.util.find_spec("squidpy") is None:
        raise ImportError("squidpy:add_spatial_neighbors needs squidpy: pip install 'annchain-anndata[squidpy]'")


@step(
    "squidpy:add_spatial_neighbors",
    default="squidpy",
    reads={"adata": ["use", "library", "mask_obs"]},
    writes={"adata": [["obsp", "{key}_connectivities"], ["obsp", "{key}_distances"]]},
    validate_params=_check_spatial_neighbors,
)
def add_spatial_neighbors(
    adata: ad.AnnData,
    *,
    use: Field,
    key: str = "spatial",
    library: list[Field] = [],  # noqa: B006
    mask_obs: Field | None = None,
    radius: float | None = None,
    n_neighs: int = 6,
    delaunay: bool = False,
) -> None:
    """Spatial neighbours of the ``use`` coordinates (an obsm field) into ``[obsp, {key}_connectivities]`` and
    ``[obsp, {key}_distances]``.

    Delaunay if ``delaunay`` (edges longer than ``radius`` dropped, if given), else every neighbour within ``radius``
    if it is set, else the ``n_neighs`` nearest: squidpy's ``spatial_neighbors_delaunay``, ``_radius`` and ``_knn``.
    Neighbours never cross values of the ``library`` obs columns (one graph per combination of their values), and
    only ``mask_obs`` rows are connected; rows outside it, or with a ``library`` value missing, get no neighbours.
    With no such row the graphs are empty. kNN needs more than ``n_neighs`` cells per library.
    """


@implementation(
    add_spatial_neighbors,
    name="squidpy",
    accepts={"adata": {"use": ("annchain:numpy", "annchain:dask-numpy", "annchain:zarr-array")}},
    produces={},
)
def _add_spatial_neighbors(adata, *, use, key, library, mask_obs, radius, n_neighs, delaunay):
    with warnings.catch_warnings():  # squidpy 1.8 imports scanpy's readers from scanpy's top level on import
        warnings.filterwarnings("ignore", "Import from `scanpy.io`", FutureWarning)
        import squidpy as sq

    keep = np.ones(adata.n_obs, dtype=bool) if mask_obs is None else mask(adata, mask_obs)
    columns = pd.DataFrame({i: pd.Series(adata[ref(f)], copy=False).to_numpy() for i, f in enumerate(library)})
    if len(library) > 0:
        keep &= ~columns.isna().any(axis=1).to_numpy()
    rows = np.flatnonzero(keep)

    def to_all_rows(m) -> sp.csr_matrix:
        m = sp.coo_matrix(m)
        return sp.csr_matrix((m.data, (rows[m.row], rows[m.col])), shape=(adata.n_obs, adata.n_obs))

    if rows.size == 0:  # nothing to connect
        for kind in ("connectivities", "distances"):
            HANDLER.put(adata, ("obsp", f"{key}_{kind}"), sp.csr_matrix((adata.n_obs, adata.n_obs)))
        return
    obs = pd.DataFrame(index=rows.astype(str))
    if len(library) > 0:  # one library per combination of values
        obs["library"] = pd.Categorical(columns.iloc[rows].groupby(list(columns.columns), observed=True).ngroup())
    if not delaunay and radius is None:
        sizes = obs["library"].value_counts() if len(library) > 0 else pd.Series([rows.size])
        if (smallest := int(sizes.min())) <= n_neighs:
            raise ValueError(f"a library has {smallest} cells to connect; kNN with n_neighs={n_neighs} needs more")
    scratch = ad.AnnData(obs=obs, obsm={"spatial": np.asarray(adata[ref(use)])[rows]})
    kwargs = {"library_key": "library" if len(library) > 0 else None, "copy": True}
    if delaunay:
        result = sq.gr.spatial_neighbors_delaunay(scratch, radius=radius, **kwargs)
    elif radius is not None:
        result = sq.gr.spatial_neighbors_radius(scratch, radius=radius, **kwargs)
    else:
        result = sq.gr.spatial_neighbors_knn(scratch, n_neighs=n_neighs, **kwargs)

    HANDLER.put(adata, ("obsp", f"{key}_connectivities"), to_all_rows(result.connectivities))
    HANDLER.put(adata, ("obsp", f"{key}_distances"), to_all_rows(result.distances))
