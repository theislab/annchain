"""AnnData for annchain: the ``anndata:anndata`` type, the steps that load, write and reshape it, and analysis steps.

``anndata:load`` and ``anndata:write`` read and write zarr (or ``.h5ad``) stores with zarrs' codec pipeline;
``anndata:select``, ``anndata:sort`` and ``anndata:concat`` make a new AnnData; ``anndata:sort`` with a ``target``
writes sorted cells to a zarr store a block at a time.

Each step's implementation is named after the library it calls; other packages add theirs under their own prefix
(``implementation(add_pca, name="rapids:gpu", ...)``).
"""

from annchain_anndata._fitted import add_pca, add_whitening, add_zscore
from annchain_anndata._io import load, memory_size, write
from annchain_anndata._labels import add_mask, add_split_labels
from annchain_anndata._normalize import add_normalized
from annchain_anndata._ops import add_materialized
from annchain_anndata._reshape import concat, select, sort
from annchain_anndata._squidpy import add_spatial_neighbors

__all__ = [
    "add_mask",
    "add_materialized",
    "add_normalized",
    "add_pca",
    "add_spatial_neighbors",
    "add_split_labels",
    "add_whitening",
    "add_zscore",
    "concat",
    "load",
    "memory_size",
    "select",
    "sort",
    "write",
]
