"""Steps that move fields: into memory, or from another AnnData."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import anndata as ad
import numpy as np
import pandas as pd
from annchain import step
from annchain.fields.utils import format_field
from anndata.acc import AdRef, GraphAcc, ItemAcc, LayerAcc, MultiAcc
from fast_array_utils import types as fau

from annchain_anndata._fields import ARRAY_SLOTS, HANDLER, check_out_fits_use, field_in, is_backed, path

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


def _check_fields(fields: list[AdRef | LayerAcc | MultiAcc], out: list[AdRef | MultiAcc]) -> None:
    if len(fields) != len(out):
        raise ValueError(f"out names one field for each of fields; got {len(out)} for {len(fields)}")
    if len(set(map(path, out))) != len(out):
        raise ValueError(f"out names each field once; got {[list(path(o)) for o in out]}")
    for f, o in zip(fields, out, strict=True):
        field_in("fields", f, ("obs", "obsm", "layers"))
        field_in("out", o, ("obs", "var", "obsm", "varm"))
        if (path(f)[0] == "obs") != (path(o)[0] in ("obs", "var")):
            raise ValueError(
                "an obs column goes to an obs or var column, an array to obsm or varm; "
                f"got {list(path(f))} to {list(path(o))}"
            )


def _rows_by_name(x: Any, f: AdRef | LayerAcc | MultiAcc, rows: np.ndarray, names: pd.Index) -> Any:
    """``x``, field ``f`` of ``other_adata``, at ``rows``: the target's ``names``, in their order."""
    if np.array_equal(rows, np.arange(x.shape[0])):
        return x.array if isinstance(x, pd.Series) else x
    if isinstance(x, pd.Series):
        return x.array.take(rows)
    if isinstance(x, pd.DataFrame):
        return x.iloc[rows].set_axis(names)
    if is_backed(x):
        raise TypeError(
            f"{format_field(path(f))} is backed and has other rows than the target, or another order; "
            "load it lazy, or into memory"
        )
    return x[rows]


@step(
    "anndata:add_fields",
    reads={"adata": [], "other_adata": ["fields"]},
    writes={"adata": ["out"]},
    validate_params=_check_fields,
)
def add_fields(
    adata: ad.AnnData,
    other_adata: ad.AnnData,
    *,
    fields: list[AdRef | LayerAcc | MultiAcc],
    out: list[AdRef | MultiAcc],
):
    """Fields of ``other_adata`` added to ``adata``, its rows matched by name.

    Each row of ``other_adata`` is a cell or a feature of ``adata``: an ``obs`` column or an ``obsm`` or ``layers``
    array of ``other_adata`` goes to the ``obs`` / ``obsm`` field ``out`` by obs names, or to ``var`` / ``varm`` by
    var names. Rows are matched with pandas' index lookup: ``other_adata``'s obs names, each named once, against
    ``adata``'s obs or var names. Every name of ``adata`` needs a row; ``other_adata`` may have more. Values are taken
    as they are, not computed, so a field gives the same values whether it is a numpy, scipy sparse, dask or backed
    array.

    Parameters
    ----------
    fields
        The fields of ``other_adata`` to add: ``obs`` columns, or ``obsm`` or ``layers`` arrays.
    out
        The field of ``adata`` each of ``fields`` goes to, in order, each named once: an ``obs`` column goes to an
        ``obs`` or ``var`` column, an array to ``obsm`` or ``varm``.

    Notes
    -----
    When ``other_adata`` has exactly ``adata``'s rows in its order, fields are shared as they are, in memory, lazy or
    backed: nothing is read or copied. Otherwise the rows ``adata`` needs are taken, in its order: an array in memory
    is copied at those rows, a lazy array stays lazy, and a backed one is refused.

    Examples
    --------
    - {step: "anndata:add_fields", inputs: {adata: adata, other_adata: genes}, fields: [[obs, ensembl_id]], out: [[var, ensembl_id]]}
    - {step: "anndata:add_fields", inputs: {adata: adata, other_adata: reference}, fields: [[obsm, umap], [obs, cell_type]], out: [[obsm, umap], [obs, cell_type]]}
    """
    names = other_adata.obs_names
    if names.has_duplicates:
        raise ValueError(f"other_adata names each row once; {list(names[names.duplicated()][:5])} are repeated")
    for f, o in zip(fields, out, strict=True):
        target = adata.obs_names if path(o)[0] in ("obs", "obsm") else adata.var_names
        rows = names.get_indexer(target)
        if (rows < 0).any():
            raise KeyError(
                f"other_adata has no row for {list(target[rows < 0][:5])}, which {format_field(path(o))} needs"
            )
        HANDLER.put(adata, o, _rows_by_name(other_adata[f], f, rows, target))


def _values(adata: ad.AnnData, f: AdRef) -> list[str]:
    """The values present in the column ``f``, missing values left out; strings, as uns keys are."""
    values = list(pd.Series(adata[f]).dropna().unique())
    if not all(isinstance(v, str) for v in values):
        raise TypeError(
            f"{format_field(path(f))} holds values that are not strings; a table per value is keyed by them"
        )
    _check_keys(format_field(path(f)), values)
    return values


def _check_keys(what: str, values: list[str]) -> None:
    """Raise if a value cannot be an ``uns`` key that anndata writes: one holding ``/``."""
    if len(slashed := [v for v in values if "/" in v]) > 0:
        raise ValueError(f"{what} has values with '/', which anndata cannot write as uns keys: {slashed[:5]}")


def _check_one_hot(use: AdRef, out: ItemAcc, categories: list[str] | None) -> None:
    field_in("use", use, ("obs", "var"))
    field_in("out", out, ("uns",))
    if categories is None:
        return
    if isinstance(categories, str):
        raise TypeError(f"categories is a list of values, e.g. [{categories!r}]")
    if len(set(categories)) != len(categories):
        raise ValueError(f"categories names each value once; got {categories}")
    _check_keys("categories", categories)


@step("anndata:add_one_hot", reads={"adata": ["use"]}, writes={"adata": ["out"]}, validate_params=_check_one_hot)
def add_one_hot(adata: ad.AnnData, *, use: AdRef, out: ItemAcc, categories: list[str] | None = None):
    """A float32 one-hot vector per value of the column ``use``: ``{value: vector}`` in the ``uns`` field ``out``.

    The vectors are the rows of numpy's identity matrix, one per category, in the order of the categories. The values
    of ``use`` are its distinct values, missing values left out; they are strings. ``use`` is a column, in memory, so
    the result does not depend on how the AnnData's arrays are held.

    Parameters
    ----------
    use
        An ``obs`` or ``var`` column of strings, none with ``/`` (anndata cannot write it as an ``uns`` key).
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
    present = _values(adata, use)
    if categories is None:
        categories = sorted(present)
    elif len(unknown := sorted(set(present) - set(categories))) > 0:
        raise ValueError(f"{format_field(path(use))} has values {unknown[:5]} that are not in categories")
    HANDLER.put(adata, out, dict(zip(categories, np.eye(len(categories), dtype=np.float32), strict=True)))
