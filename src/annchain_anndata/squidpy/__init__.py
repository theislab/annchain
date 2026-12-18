"""squidpy's spatial neighbour steps: the ``squidpy`` extra. They import it when they run, not when registered."""

from annchain_anndata.squidpy._neighbors import (
    add_spatial_neighbors_delaunay,
    add_spatial_neighbors_knn,
    add_spatial_neighbors_radius,
)

__all__ = ["add_spatial_neighbors_delaunay", "add_spatial_neighbors_knn", "add_spatial_neighbors_radius"]
