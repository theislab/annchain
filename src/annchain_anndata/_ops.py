"""Steps that read fields into memory."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
from annchain import step
from annchain.fields import Field
from annchain.fields.utils import format_field
from fast_array_utils import types as fau

from annchain_anndata._fields import ARRAY_SLOTS, HANDLER, array_ref, check_out_fits_use, field_in

if TYPE_CHECKING:
    from anndata.typing import AlignedArray


def _check_materialized(use: Field, out: Field) -> None:
    field_in("use", use)
    field_in("out", out, ARRAY_SLOTS)
    check_out_fits_use(use, out)


@step(
    "anndata:add_materialized",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_materialized,
)
def add_materialized(adata: ad.AnnData, *, use: Field, out: Field):
    """``use`` read into memory as ``out``: the same layout and dtype."""
    value: AlignedArray = adata[array_ref(use)]
    if isinstance(value, fau.DaskArray):
        value = value.compute()
    elif isinstance(value, fau.CSDataset):
        value = value.to_memory()
    elif isinstance(value, fau.ZarrArray | fau.H5Dataset):
        value = value[...]
    elif isinstance(value, np.ndarray | fau.CSBase | fau.CupyArray | fau.CupyCSMatrix):  # a read-only view of ``use``
        value = value.copy()
    else:
        raise TypeError(f"use {format_field(use)} is a {type(value).__name__}, which cannot be read into memory")
    HANDLER.put(adata, out, value)
