"""AnnData steps for annchain: selecting, sorting, loading and materializing AnnData, labels and masks, and the
scanpy-like transforms. Each step's own implementation is named after the library it calls, so other packages can add
backends as named alternatives (``implementation(add_pca, name="rapids:gpu", ...)``).
"""

from annchain_anndata._fitted import add_pca, add_whitening, add_zscore
from annchain_anndata._labels import add_mask, add_split_labels
from annchain_anndata._load import load_anndata
from annchain_anndata._normalize import add_normalized
from annchain_anndata._ops import add_materialized, materialize, select, sort

__all__ = [
    "add_mask",
    "add_materialized",
    "add_normalized",
    "add_pca",
    "add_split_labels",
    "add_whitening",
    "add_zscore",
    "load_anndata",
    "materialize",
    "select",
    "sort",
]
