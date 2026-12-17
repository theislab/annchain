"""Steps that read fields into memory."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
from annchain import step
from annchain.fields.utils import format_field
from anndata.acc import GraphAcc, LayerAcc, MultiAcc
from fast_array_utils import types as fau

from annchain_anndata._fields import ARRAY_SLOTS, HANDLER, check_out_fits_use, field_in, path

if TYPE_CHECKING:
    from anndata.typing import AlignedArray


def _check_materialized(use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc) -> None:
    field_in("use", use, ARRAY_SLOTS)
    field_in("out", out, ARRAY_SLOTS)
    check_out_fits_use(use, out)


@step(
    "anndata:add_materialized",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_materialized,
)
def add_materialized(adata: ad.AnnData, *, use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc):
    """``use`` read into memory as ``out``: the same layout and dtype.

    A dask array is computed, an AnnData sparse dataset read with ``to_memory``, a zarr array read whole; the values
    are the stored ones, unchanged. A ``use`` already in memory is copied.

    Parameters
    ----------
    use
        The field to read, lazy or backed.
    out
        The array field to write.

    Notes
    -----
    Takes ``use`` in memory, lazy or backed, and loads all of it into memory: a dense array stays dense, a sparse one
    sparse in its format, in its dtype.

    Examples
    --------
    - {step: "anndata:add_materialized", inputs: {adata: adata}, use: [layers, null], out: [layers, X_in_memory]}
    - {step: "anndata:add_materialized", inputs: {adata: adata}, use: [obsm, pca], out: [obsm, pca_in_memory]}
    """
    value: AlignedArray = adata[use]
    if isinstance(value, fau.DaskArray):
        value = value.compute()
    elif isinstance(value, fau.CSDataset):
        value = value.to_memory()
    elif isinstance(value, fau.ZarrArray | fau.H5Dataset):
        value = value[...]
    elif isinstance(value, np.ndarray | fau.CSBase | fau.CupyArray | fau.CupyCSMatrix):  # a read-only view of ``use``
        value = value.copy()
    else:
        raise TypeError(f"use {format_field(path(use))} is a {type(value).__name__}, which cannot be read into memory")
    HANDLER.put(adata, out, value)
