"""AnnData for annchain: the ``anndata:anndata`` type, the steps that load, write and reshape it, and analysis steps.

``anndata:load`` and ``anndata:write`` read and write zarr (or ``.h5ad``) stores with zarrs' codec pipeline;
``anndata:select_fields`` keeps some fields; ``anndata:select``, ``anndata:sort`` and ``anndata:concat`` make a new
AnnData; ``anndata:sort`` with a ``target`` writes sorted cells to a zarr store a block at a time. ``HANDLER`` is the
field handler of ``anndata:anndata``, for steps that parse or list fields of an AnnData.
"""

from annchain_anndata._fields import HANDLER
from annchain_anndata._fitted import add_hvg, add_pca, add_whitening, add_zscore
from annchain_anndata._io import load, write
from annchain_anndata._labels import add_mask, add_split_labels
from annchain_anndata._normalize import add_normalized
from annchain_anndata._ops import add_materialized
from annchain_anndata._reshape import concat, select, select_fields, sort
from annchain_anndata._squidpy import (
    add_spatial_neighbors_delaunay,
    add_spatial_neighbors_knn,
    add_spatial_neighbors_radius,
)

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
