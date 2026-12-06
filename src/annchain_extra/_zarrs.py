"""``zarrs`` implementations of ``anndata:load`` and ``anndata:write``: annchain's own, with zarrs' codec pipeline."""

from collections.abc import Iterator
from contextlib import contextmanager

import zarr
from annchain import implementation

from annchain_extra._io import load, write


@contextmanager
def _zarrs() -> Iterator[None]:
    """Zarrs' codec pipeline for the reads and writes inside the block; lazy and backed arrays read later use zarr's."""
    with zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}):
        yield


@implementation(load, name="zarrs", accepts={}, produces={})
def _load(source, *, fields, lazy, backed):
    with _zarrs():
        return load.implementation("anndata").fn(source, fields=fields, lazy=lazy, backed=backed)


@implementation(write, name="zarrs", accepts={}, produces={})
def _write(adata, *, target, fields):
    with _zarrs():
        return write.implementation("anndata").fn(adata, target=target, fields=fields)
