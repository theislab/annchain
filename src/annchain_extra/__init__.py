"""AnnData for annchain: the ``anndata:anndata`` type, the steps that load, write and reshape it, and analysis steps.

``anndata:load`` and ``anndata:write`` read and write zarr (or ``.h5ad``) stores, each with an ``anndata`` and a
``zarrs`` implementation; ``anndata:select``, ``anndata:sort`` and ``anndata:concat`` make a new AnnData.

Each step's implementation is named after the library it calls; other packages add theirs under their own prefix
(``implementation(add_pca, name="rapids:gpu", ...)``).
"""

from annchain_extra import _zarrs  # noqa: F401  registers the zarrs implementations
from annchain_extra._fitted import add_pca, add_whitening, add_zscore
from annchain_extra._io import load, write
from annchain_extra._labels import add_mask, add_split_labels
from annchain_extra._normalize import add_normalized
from annchain_extra._ops import add_materialized, materialize
from annchain_extra._reshape import concat, select, sort

__all__ = [
    "add_mask",
    "add_materialized",
    "add_normalized",
    "add_pca",
    "add_split_labels",
    "add_whitening",
    "add_zscore",
    "concat",
    "load",
    "materialize",
    "select",
    "sort",
    "write",
]
