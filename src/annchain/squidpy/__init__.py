"""squidpy's spatial neighbour steps: the ``squidpy`` extra. They import it when they run, not when registered."""

from annchain.squidpy._neighbors import (
    spatial_neighbors_delaunay,
    spatial_neighbors_knn,
    spatial_neighbors_radius,
)

__all__ = ["spatial_neighbors_delaunay", "spatial_neighbors_knn", "spatial_neighbors_radius"]
