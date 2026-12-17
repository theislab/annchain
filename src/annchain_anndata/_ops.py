"""Steps that move fields: into memory, or from another AnnData."""

from __future__ import annotations

from typing import TYPE_CHECKING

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


def _check_fields(use: AdRef | LayerAcc | MultiAcc, out: AdRef | MultiAcc) -> None:
    field_in("use", use, ("obs", "obsm", "layers"))
    field_in("out", out, ("obs", "var", "obsm", "varm"))
    if (path(use)[0] == "obs") != (path(out)[0] in ("obs", "var")):
        raise ValueError(
            f"an obs column goes to an obs or var column, an array to obsm or varm; got {list(path(use))} to "
            f"{list(path(out))}"
        )


@step(
    "anndata:add_fields",
    reads={"adata": [], "other_adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_fields,
)
def add_fields(adata: ad.AnnData, other_adata: ad.AnnData, *, use: AdRef | LayerAcc | MultiAcc, out: AdRef | MultiAcc):
    """The field ``use`` of ``other_adata`` added to ``adata`` as ``out``, rows matched by name.

    Each row of ``other_adata`` is a cell or a feature of ``adata``, named by its obs name: an ``obs`` column or an
    ``obsm`` or ``layers`` array goes to an ``obs`` / ``obsm`` field by obs names, or to ``var`` / ``varm`` by var
    names. Every name of ``adata`` needs a row; ``other_adata`` may have more.

    Parameters
    ----------
    use
        An ``obs`` column, or an ``obsm`` or ``layers`` array, of ``other_adata``.
    out
        An ``obs`` or ``var`` column for a column, an ``obsm`` or ``varm`` array for an array.

    Notes
    -----
    When ``other_adata`` has exactly ``adata``'s rows in its order, ``use`` is shared as it is: nothing is read. Otherwise
    an array in memory is copied at the rows ``adata`` needs, a lazy one stays lazy, and a backed one is refused.

    Examples
    --------
    - {step: "anndata:add_fields", inputs: {adata: adata, other_adata: genes}, use: [obs, ensembl_id], out: [var, ensembl_id]}
    - {step: "anndata:add_fields", inputs: {adata: adata, other_adata: reference}, use: [obsm, umap], out: [obsm, umap]}
    """
    names = other_adata.obs_names
    if names.has_duplicates:
        raise ValueError(f"other_adata has repeated names: {list(names[names.duplicated()][:5])}")
    target = adata.obs_names if path(out)[0] in ("obs", "obsm") else adata.var_names
    rows = names.get_indexer(target)
    if (rows < 0).any():
        raise KeyError(f"other_adata has no row for {list(target[rows < 0][:5])}")
    x = other_adata[use]
    if not np.array_equal(rows, np.arange(len(names))):
        if is_backed(x):
            raise TypeError(f"{format_field(path(use))} is backed and in other rows; load it lazy, or into memory")
        x = x.iloc[rows] if isinstance(x, pd.DataFrame) else x[rows]
    HANDLER.put(adata, out, x)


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
