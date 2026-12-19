"""annchain: chained steps over AnnData that declare the fields they read and write.

``import annchain`` gives the engine's API (``Plan``, ``Chain``, ``step``, ``get_step``, …, from ``annchain_core``)
and AnnData's steps: the ``anndata:anndata`` type, the steps that load, write and reshape it, and analysis steps.

``anndata:load`` and ``anndata:write`` read and write zarr (or ``.h5ad``) stores with zarrs' codec pipeline;
``anndata:select_fields`` keeps some fields; ``anndata:select``, ``anndata:sort`` and ``anndata:concat`` make a new
AnnData; ``anndata:sort`` with a ``target`` writes sorted cells to a zarr store a block at a time. ``HANDLER`` is the
adapter that registers AnnData fields with the engine. Run steps in a plan and request results with ``returns``.
"""

from annchain_core import *  # noqa: F403  the engine's API
from annchain_core import __all__ as _engine

from annchain.anndata import (
    add_mask,
    add_materialized,
    add_split_labels,
    add_whitening,
    concat,
    load,
    select,
    select_fields,
    sort,
    write,
)
from annchain.scanpy import add_hvg, add_normalized, add_pca, add_zscore
from annchain.squidpy import (
    add_spatial_neighbors_delaunay,
    add_spatial_neighbors_knn,
    add_spatial_neighbors_radius,
)
from annchain.utils import HANDLER

__all__ = [
    *_engine,
    "HANDLER",
    "add_hvg",
    "add_mask",
    "add_materialized",
    "add_normalized",
    "add_pca",
    "add_spatial_neighbors_delaunay",
    "add_spatial_neighbors_knn",
    "add_spatial_neighbors_radius",
    "add_split_labels",
    "add_whitening",
    "add_zscore",
    "concat",
    "load",
    "select",
    "select_fields",
    "sort",
    "write",
]
