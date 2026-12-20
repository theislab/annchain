"""annchain: chained steps over AnnData that declare the fields they read and write.

``import annchain`` gives AnnData's steps: the ``anndata:anndata`` type, the steps that load, write and reshape it,
and analysis steps. The engine's API (``Plan``, ``Chain``, ``step``, …) is ``annchain_core``'s.

``anndata:load`` and ``anndata:write`` read and write zarr (or ``.h5ad``) stores with zarrs' codec pipeline;
``anndata:select_fields`` keeps some fields; ``anndata:select``, ``anndata:sort`` and ``anndata:concat`` make a new
AnnData; ``anndata:sort`` with a ``target`` writes sorted cells to a zarr store a block at a time. ``HANDLER`` is the
field handler of ``anndata:anndata``. Run steps in a plan and request results with ``returns``.
"""

from annchain._preflight import SameRepresentationAs, preflight, representations
from annchain._utils import HANDLER
from annchain.anndata import (
    concat,
    load,
    select,
    select_fields,
    sort,
    split_labels,
    write,
)
from annchain.scanpy import highly_variable_genes, log1p, normalize_total, pca
from annchain.squidpy import (
    spatial_neighbors_delaunay,
    spatial_neighbors_knn,
    spatial_neighbors_radius,
)

__all__ = [
    "HANDLER",
    "SameRepresentationAs",
    "preflight",
    "representations",
    "highly_variable_genes",
    "log1p",
    "normalize_total",
    "pca",
    "spatial_neighbors_delaunay",
    "spatial_neighbors_knn",
    "spatial_neighbors_radius",
    "split_labels",
    "concat",
    "load",
    "select",
    "select_fields",
    "sort",
    "write",
]
