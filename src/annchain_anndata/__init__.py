"""AnnData for annchain: the AnnData type and its fields, loading and writing stores, and steps on AnnData.

Each step's implementation is named after the library it calls; other packages add theirs under their own prefix
(``implementation(add_pca, name="rapids:gpu", ...)``).
"""

from annchain_anndata._fields import CSC_DATASET, CSR_DATASET, AnnDataFields, X
from annchain_anndata._fitted import add_pca, add_whitening, add_zscore
from annchain_anndata._io import load, write
from annchain_anndata._labels import add_mask, add_split_labels
from annchain_anndata._normalize import add_normalized
from annchain_anndata._ops import add_materialized, concat, materialize, select, sort

__all__ = [
    "CSC_DATASET",
    "CSR_DATASET",
    "AnnDataFields",
    "X",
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
