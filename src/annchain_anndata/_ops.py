"""Steps that read fields into memory, or encode a column."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
from annchain import step
from annchain.fields.utils import format_field
from anndata.acc import AdRef, GraphAcc, ItemAcc, LayerAcc, MultiAcc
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
    """``use`` read into memory as ``out``: the same layout and dtype."""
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


def _check_keys(what: str, values: list) -> None:
    """Raise unless ``values`` can be ``uns`` keys that anndata writes: non-empty strings without ``/``."""
    if len(bad := [v for v in values if not isinstance(v, str) or v == "" or "/" in v]) > 0:
        raise ValueError(f"{what} has values that are not uns keys (non-empty strings without '/'): {bad[:5]}")


def _check_one_hot(use: AdRef, out: ItemAcc, categories: list[str] | None) -> None:
    field_in("use", use, ("obs", "var"))
    field_in("out", out, ("uns",))
    if categories is None:
        return
    if isinstance(categories, str):
        raise TypeError(f"categories is a list of values, e.g. [{categories!r}]")
    _check_keys("categories", categories)
    if len(set(categories)) != len(categories):
        raise ValueError(f"categories names each value once; got {categories}")


@step("anndata:add_one_hot", reads={"adata": ["use"]}, writes={"adata": ["out"]}, validate_params=_check_one_hot)
def add_one_hot(adata: ad.AnnData, *, use: AdRef, out: ItemAcc, categories: list[str] | None = None):
    """A float32 one-hot vector per value of the column ``use``: ``{value: vector}`` in the ``uns`` field ``out``.

    The ``i``-th category's vector is 1 at position ``i``. Missing values are left out. A written table is read back
    with its keys sorted, so look vectors up by value rather than stacking them in dict order.

    Parameters
    ----------
    use
        An ``obs`` or ``var`` column of non-empty strings without ``/``, which anndata writes as ``uns`` keys.
    out
        The ``uns`` field the table goes to.
    categories
        The vocabulary, in its order, each value once; every value present must be in it, and every category gets a
        vector, so stores coded with one list share one table. Without it, the values present, sorted.

    Notes
    -----
    Writes one dense float32 numpy vector per category, as long as the number of categories: the table takes
    ``4 * n**2`` bytes for ``n`` categories, in memory.

    Examples
    --------
    - {step: "anndata:add_one_hot", inputs: {adata: adata}, use: [obs, cell_line], out: [uns, cell_line_one_hot], categories: [A549, K562, MCF7]}
    - {step: "anndata:add_one_hot", inputs: {adata: adata}, use: [obs, drug], out: [uns, drug_one_hot]}
    """
    present = list(pd.Series(adata[use]).dropna().unique())
    _check_keys(format_field(path(use)), present)
    if categories is None:
        categories = sorted(present)
    elif len(unknown := sorted(set(present) - set(categories))) > 0:
        raise ValueError(f"{format_field(path(use))} has values {unknown[:5]} that are not in categories")
    HANDLER.put(adata, out, dict(zip(categories, np.eye(len(categories), dtype=np.float32), strict=True)))
