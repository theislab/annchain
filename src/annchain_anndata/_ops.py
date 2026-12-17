"""Steps that read fields into memory."""

from __future__ import annotations

from typing import Any

import anndata as ad
from annchain import step
from annchain.fields import Field
from fast_array_utils import types as fau

from annchain_anndata._fields import ARRAY_SLOTS, HANDLER, check_out_fits_use, field_in, ref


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
    value: Any = adata[ref(use)]  # an array: use is an array field (_check_materialized)
    if isinstance(value, fau.DaskArray):
        value = value.compute()
    elif isinstance(value, fau.CSDataset):
        value = value.to_memory()
    elif isinstance(value, fau.ZarrArray):
        value = value[...]
    else:  # in memory already, a read-only view of ``use``
        value = value.copy()
    HANDLER.put(adata, out, value)
