"""Analysis steps on AnnData for annchain, and ``zarrs`` implementations of ``anndata:load`` and ``anndata:write``.

The AnnData type and its load, write, select, sort and concat steps are in annchain.anndata.

Each step's implementation is named after the library it calls; other packages add theirs under their own prefix
(``implementation(add_pca, name="rapids:gpu", ...)``).
"""

from annchain_extra import _zarrs  # noqa: F401  registers the zarrs implementations
from annchain_extra._fitted import add_pca, add_whitening, add_zscore
from annchain_extra._labels import add_mask, add_split_labels
from annchain_extra._normalize import add_normalized
from annchain_extra._ops import add_materialized, materialize

__all__ = [
    "add_mask",
    "add_materialized",
    "add_normalized",
    "add_pca",
    "add_split_labels",
    "add_whitening",
    "add_zscore",
    "materialize",
]
