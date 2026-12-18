"""AnnData for annchain: the ``anndata:anndata`` type, the steps that load, write and reshape it, and analysis steps.

``anndata:load`` and ``anndata:write`` read and write zarr (or ``.h5ad``) stores with zarrs' codec pipeline;
``anndata:select_fields`` keeps some fields; ``anndata:select``, ``anndata:sort`` and ``anndata:concat`` make a new
AnnData; ``anndata:sort`` with a ``target`` writes sorted cells to a zarr store a block at a time. ``HANDLER`` is the
field handler of ``anndata:anndata``, for steps that parse or list fields of an AnnData.
"""

from annchain_anndata.anndata import (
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
from annchain_anndata.scanpy import add_hvg, add_normalized, add_pca, add_zscore
from annchain_anndata.squidpy import (
    add_spatial_neighbors_delaunay,
    add_spatial_neighbors_knn,
    add_spatial_neighbors_radius,
)
from annchain_anndata.utils import HANDLER

__all__ = [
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
