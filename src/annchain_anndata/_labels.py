from __future__ import annotations

from collections.abc import Collection
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
from annchain import step
from annchain.fields.utils import format_field
from anndata.acc import AdRef, GraphAcc, LayerAcc, MultiAcc
from fast_array_utils import stats
from fast_array_utils import types as fau

from annchain_anndata._fields import (
    HANDLER,
    check_positive_int,
    field_in,
    is_backed,
    kind,
    mask,
    path,
)


def assign(groups: Collection[Any], *, test=(), val=(), test_frac=0.0, val_frac=0.0, seed=0) -> dict[Any, str]:
    """Group -> label. Explicit ``test`` / ``val`` groups win; otherwise whole groups are drawn at random."""
    groups = sorted(groups, key=str)
    if len(test) > 0 or len(val) > 0:
        if len(unknown := (set(test) | set(val)) - set(groups)) > 0:
            raise ValueError(f"{sorted(unknown, key=str)} are not groups; groups are {groups}")
        return {g: "test" if g in test else "val" if g in val else "train" for g in groups}
    order = np.random.default_rng(seed).permutation(groups)
    n_test, n_val = round(test_frac * len(order)), round(val_frac * len(order))
    if (test_frac > 0 and n_test == 0) or (val_frac > 0 and n_val == 0) or 0 < len(order) <= n_test + n_val:
        raise ValueError(f"{len(order)} groups are too few for test_frac={test_frac}, val_frac={val_frac}")
    return {g: "test" if i < n_test else "val" if i < n_test + n_val else "train" for i, g in enumerate(order)}


def _check_split(
    out: AdRef,
    group_by: list[AdRef],
    shared: AdRef | None,
    test: Collection[str],
    val: Collection[str],
    test_frac: float,
    val_frac: float,
) -> None:
    field_in("out", out, ("obs",))
    field_in("shared", shared, ("obs",))
    if len(outside := [format_field(p) for p in map(path, group_by) if len(p) != 2 or p[0] != "obs"]) > 0:
        raise ValueError(f"group_by names obs columns, got {', '.join(outside)}")
    if (len(test) > 0 or len(val) > 0) and len(group_by) == 0:
        raise ValueError("test and val name groups; give group_by")
    if len(both := sorted(set(test) & set(val), key=str)) > 0:
        raise ValueError(f"{both} are both test and val groups")
    if test_frac < 0 or val_frac < 0:
        raise ValueError(f"fractions are not negative: test_frac={test_frac}, val_frac={val_frac}")
    if len(test) == 0 and len(val) == 0 and test_frac + val_frac >= 1:
        raise ValueError(f"test_frac + val_frac is {test_frac + val_frac}, which leaves nothing to train on")


@step(
    "anndata:add_split_labels",
    reads={"adata": ["group_by", "shared"]},
    writes={"adata": ["out"]},
    validate_params=_check_split,
)
def add_split_labels(
    adata: ad.AnnData,
    *,
    out: AdRef,
    group_by: list[AdRef] = [],  # noqa: B006
    shared: AdRef | None = None,
    test: Collection[str] = (),
    val: Collection[str] = (),
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    seed: int = 0,
) -> None:
    """``train`` / ``val`` / ``test`` per row into an obs column; nothing is cut.

    With ``group_by``, whole groups (values of one column, or combinations of several, written ``"a|b"``) are held out:
    the named ``test`` / ``val`` groups, or fractions of this store's groups, drawn with numpy's ``default_rng(seed)``
    from the groups sorted by name: ``round(test_frac * n_groups)`` are test and ``round(val_frac * n_groups)`` val.
    Groups too few to give each non-zero fraction one group and leave one to train on are refused. Without
    ``group_by``, each row is drawn at random: test with probability ``test_frac``, val with ``val_frac``. Rows where
    the obs mask ``shared`` is true get ``all``: usable by every split, e.g. controls; they are left out of the groups
    drawn.

    Parameters
    ----------
    out
        The obs column to write.
    group_by
        Obs columns whose values, or combinations of values, are held out whole.
    shared
        An obs mask; rows where it is true get ``all`` (make it with ``anndata:add_mask``).
    test
        The groups to hold out as test. With ``test`` or ``val``, the fractions are not used.
    val
        The groups to hold out as val.
    test_frac
        The fraction of groups (or rows) drawn as test.
    val_frac
        The fraction of groups (or rows) drawn as val.
    seed
        The random seed.

    Notes
    -----
    Reads obs columns, which are in memory. Writes a categorical column of categories ``train``, ``val``, ``test``,
    ``all`` and ``none``.

    Examples
    --------
    - {step: "anndata:add_split_labels", inputs: {adata: adata}, out: [obs, split], group_by: [[obs, drug]], shared: [obs, is_control], test: [drug_a], val: [drug_b]}
    - {step: "anndata:add_split_labels", inputs: {adata: adata}, out: [obs, split], group_by: [[obs, donor], [obs, plate]], test_frac: 0.2, val_frac: 0.1, seed: 1}
    - {step: "anndata:add_split_labels", inputs: {adata: adata}, out: [obs, split], test_frac: 0.1, val_frac: 0.1}
    """
    is_shared = np.zeros(adata.n_obs, dtype=bool) if shared is None else mask(adata, shared)
    if len(group_by) > 0:
        cols: pd.DataFrame = adata.obs[[path(column)[1] for column in group_by]]  # type: ignore[assignment]  # in memory
        name = cols.iloc[:, 0].astype(object) if len(group_by) == 1 else cols.astype(str).agg("|".join, axis=1)
        table = assign(set(name[~is_shared]), test=test, val=val, test_frac=test_frac, val_frac=val_frac, seed=seed)
        labels = name.map(table).to_numpy(dtype=object)
    else:
        draw = np.random.default_rng(seed).random(adata.n_obs)
        labels = np.where(draw < test_frac, "test", np.where(draw < test_frac + val_frac, "val", "train"))
    labels = np.where(is_shared, "all", labels)
    HANDLER.put(adata, out, pd.Categorical(labels, categories=["train", "val", "test", "all", "none"]))


def _check_mask(
    use: AdRef | LayerAcc | MultiAcc | GraphAcc, out: AdRef, values: Collection | None, block_rows: int
) -> None:
    check_positive_int("block_rows", block_rows)
    if isinstance(values, str):
        raise TypeError(f"values is a list of values, e.g. [{values!r}]")
    if values is None:
        field_in("out", out, ("obs", "var"))
        axis = path(out)[0]
        field_in("use", use, ("layers", f"{axis}m", f"{axis}p"))
    else:
        field_in("use", use, ("obs", "var"))
        field_in("out", out, (path(use)[0],))  # a column of the same axis


def _nonzero(x: Any, along: Literal[0, 1], block_rows: int) -> np.ndarray:
    """Whether each row (``along=1``) or column (``along=0``) of ``x`` has a non-zero entry.

    A backed ``x`` is read ``block_rows`` rows at a time.
    """

    def count(block) -> np.ndarray:  # entries per row (column); asarray computes a dask sum
        return np.asarray(stats.sum(block.astype(bool), axis=along)).ravel()  # astype: != canonicalizes in place

    if is_backed(x):  # a block of rows at a time
        blocks = (count(x[i : i + block_rows]) for i in range(0, x.shape[0], block_rows))
        counts = np.concatenate([np.zeros(0, int), *blocks]) if along == 1 else sum(blocks, np.zeros(x.shape[1], int))
    else:
        counts = count(x)
    return counts > 0


@step(
    "anndata:add_mask",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_mask,
)
def add_mask(
    adata: ad.AnnData,
    *,
    use: AdRef | LayerAcc | MultiAcc | GraphAcc,
    out: AdRef,
    values: Collection | None = None,
    block_rows: int = 65536,
):
    """A boolean obs or var field: where ``use``, a column of the same axis, is one of ``values``.

    pandas' ``isin`` on the column; a value not among a categorical column's categories, or not in a column of another
    dtype, is refused, and a missing value is false. Without ``values``, ``use`` is X, a layer, or an obsm or obsp
    field (varm or varp for a var ``out``), and the mask is true where its row (column) has a non-zero entry, counted
    with fast-array-utils' ``sum``: with ``anndata:select``'s ``mask``, it drops cells with no expression. The mask is
    the same for every representation of ``use``.

    Parameters
    ----------
    use
        The column to compare with ``values``; without ``values``, the array whose non-zero rows (columns) are true.
    out
        The boolean column to write, on the same axis as ``use``.
    values
        The values for which the mask is true.
    block_rows
        Rows of a backed ``use`` read at a time.

    Notes
    -----
    With ``values``, reads an obs or var column, which is in memory. Without, ``use`` is in memory, lazy (dask computes
    the counts), or backed as a dense array or CSR, read ``block_rows`` rows at a time so it is never in memory whole;
    a backed CSC array is refused, since a block of rows would read it whole. Writes a numpy ``bool`` array.

    Examples
    --------
    - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, drug], values: [DMSO], out: [obs, is_control]}
    - {step: "anndata:add_mask", inputs: {adata: adata}, use: [layers, null], out: [obs, expressed]}
    - {step: "anndata:add_mask", inputs: {adata: adata}, use: [layers, counts], out: [var, expressed]}
    """
    if values is None:
        along: Literal[0, 1] = (
            0 if path(out)[0] == "var" and path(use)[0] == "layers" else 1
        )  # varm and varp rows are features
        if isinstance(x := adata[use], fau.CSCDataset):  # a block of rows would read it whole
            raise TypeError(f"{format_field(path(use))} is {kind(x)}; load it in memory, lazy, or backed as CSR")
        HANDLER.put(adata, out, _nonzero(x, along, block_rows))
        return
    column = pd.Series(adata[use], copy=False)  # an accessor gives the column's array, not a Series
    possible = column.cat.categories if isinstance(column.dtype, pd.CategoricalDtype) else column.unique()
    wanted = pd.Index(list(values))
    if len(missing := wanted[~wanted.isin(possible)]) > 0:
        raise ValueError(f"{list(path(use))} has no value {list(missing)}")
    HANDLER.put(adata, out, column.isin(wanted).to_numpy(dtype=bool, na_value=False))
