from __future__ import annotations

from collections.abc import Collection
from typing import Any

import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import scipy.sparse as sp
from annchain import implementation, step
from annchain.fields import Field
from annchain.fields.utils import format_field
from fast_array_utils import stats

from annchain_anndata._fields import (
    ARRAY_FORMS_IN_MEMORY,
    ARRAY_FORMS_LAZY,
    BACKED_BY_ROWS,
    BLOCK_ROWS,
    HANDLER,
    field_in,
    is_backed,
    mask,
    ref,
)

LABELS = ["train", "val", "test", "all", "none"]


def assign(groups: Collection[Any], *, test=(), val=(), test_frac=0.0, val_frac=0.0, seed=0) -> dict[Any, str]:
    """Group -> label. Explicit ``test`` / ``val`` groups win; otherwise whole groups are drawn at random."""
    groups = sorted(groups, key=str)
    if len(test) > 0 or len(val) > 0:
        if unknown := (set(test) | set(val)) - set(groups):
            raise ValueError(f"{sorted(unknown, key=str)} are not groups; groups are {groups}")
        return {g: "test" if g in test else "val" if g in val else "train" for g in groups}
    order = np.random.default_rng(seed).permutation(groups)
    n_test, n_val = round(test_frac * len(order)), round(val_frac * len(order))
    if (test_frac > 0 and n_test == 0) or (val_frac > 0 and n_val == 0) or 0 < len(order) <= n_test + n_val:
        raise ValueError(f"{len(order)} groups are too few for test_frac={test_frac}, val_frac={val_frac}")
    return {g: "test" if i < n_test else "val" if i < n_test + n_val else "train" for i, g in enumerate(order)}


def _check_split(p) -> None:
    field_in(p, "out", ("obs",))
    field_in(p, "shared", ("obs",))
    if outside := [format_field(f) for f in p["group_by"] if len(f) != 2 or f[0] != "obs"]:
        raise ValueError(f"group_by names obs columns, got {', '.join(outside)}")
    if (len(p["test"]) > 0 or len(p["val"]) > 0) and len(p["group_by"]) == 0:
        raise ValueError("test and val name groups; give group_by")
    if len(both := sorted(set(p["test"]) & set(p["val"]), key=str)) > 0:
        raise ValueError(f"{both} are both test and val groups")
    if p["test_frac"] < 0 or p["val_frac"] < 0:
        raise ValueError(f"fractions are not negative: test_frac={p['test_frac']}, val_frac={p['val_frac']}")
    if len(p["test"]) == 0 and len(p["val"]) == 0 and p["test_frac"] + p["val_frac"] >= 1:
        raise ValueError(f"test_frac + val_frac is {p['test_frac'] + p['val_frac']}, which leaves nothing to train on")


@step(
    "anndata:add_split_labels",
    default="numpy",
    reads={"adata": ["group_by", "shared"]},
    writes={"adata": ["out"]},
    validate_params=_check_split,
)
def add_split_labels(
    adata: ad.AnnData,
    *,
    out: Field,
    group_by: list[Field] = [],  # noqa: B006
    shared: Field | None = None,
    test: Collection[str] = (),
    val: Collection[str] = (),
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    seed: int = 0,
) -> None:
    """``train`` / ``val`` / ``test`` per row into an obs column; nothing is cut.

    With ``group_by``, obs columns, whole groups (values of one column, or combinations of several, written ``"a|b"``)
    are held out: the named ``test`` / ``val`` groups, or fractions of this store's groups. Without it, random rows.
    Rows where the obs mask ``shared`` is true get ``all``: usable by every split, e.g. controls (make the mask with
    ``anndata:add_mask``).
    """


@implementation(add_split_labels, name="numpy", accepts={}, produces={})
def _add_split_labels(adata, *, out, group_by, shared, test, val, test_frac, val_frac, seed):
    is_shared = np.zeros(adata.n_obs, dtype=bool) if shared is None else mask(adata, shared)
    if len(group_by) > 0:
        cols = adata.obs[[f[1] for f in group_by]]
        name = cols.iloc[:, 0].astype(object) if len(group_by) == 1 else cols.astype(str).agg("|".join, axis=1)
        table = assign(
            set(name[~is_shared]),
            test=test,
            val=val,
            test_frac=test_frac,
            val_frac=val_frac,
            seed=seed,
        )
        labels = name.map(table).to_numpy(dtype=object)
    else:
        draw = np.random.default_rng(seed).random(adata.n_obs)
        labels = np.where(
            draw < test_frac,
            "test",
            np.where(draw < test_frac + val_frac, "val", "train"),
        )
    labels = np.where(is_shared, "all", labels)
    HANDLER.put(adata, out, pd.Categorical(labels, categories=LABELS))


def _check_mask(p) -> None:
    if isinstance(p["values"], str):
        raise TypeError(f"values is a list of values, e.g. [{p['values']!r}]")
    if p["values"] is None:
        field_in(p, "out", ("obs", "var"))
        axis = p["out"][0]
        field_in(p, "use", ("layers", f"{axis}m", f"{axis}p"))
    else:
        field_in(p, "use", ("obs", "var"))
        field_in(p, "out", (p["use"][0],))  # a column of the same axis


@step(
    "anndata:add_mask",
    default="numpy",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_mask,
)
def add_mask(adata: ad.AnnData, *, use: Field, out: Field, values: Collection | None = None):
    """A boolean obs or var field: where ``use``, a column of the same axis, is one of ``values``.

    Without ``values``, ``use`` is X, a layer, or an obsm or obsp field (varm or varp for a var ``out``), and the mask
    is true where its row (column) has a non-zero entry: with ``anndata:select``'s ``mask``, it drops cells with no
    expression. ``use`` is in memory, lazy, or backed as a dense array or CSR (read ``BLOCK_ROWS`` rows at a time).
    """


def _nonzero_entries(block: Any) -> Any:
    """Where ``block`` is not zero; a sparse one from its stored values (``!=`` would canonicalize it in place)."""
    if sp.issparse(block):
        return type(block)((block.data != 0, block.indices, block.indptr), shape=block.shape)
    return block != 0


def _nonzero(x: Any, along: int) -> np.ndarray:
    """Whether each row (``along=1``) or column (``along=0``) of ``x`` has a non-zero entry."""

    def count(block) -> np.ndarray:  # per row (column); asarray computes a dask sum
        entries = (
            block.map_blocks(_nonzero_entries, dtype=bool) if isinstance(block, da.Array) else _nonzero_entries(block)
        )
        return np.asarray(stats.sum(entries, axis=along)).ravel()

    if is_backed(x):  # a block of rows at a time
        blocks = (count(x[i : i + BLOCK_ROWS]) for i in range(0, x.shape[0], BLOCK_ROWS))
        counts = np.concatenate([np.zeros(0, int), *blocks]) if along == 1 else sum(blocks, np.zeros(x.shape[1], int))
    else:
        counts = count(x)
    return counts > 0


@implementation(
    add_mask,
    name="numpy",
    accepts=lambda p: (
        {}
        if p["values"] is not None
        else {"adata": {"use": (*ARRAY_FORMS_IN_MEMORY, *ARRAY_FORMS_LAZY, *BACKED_BY_ROWS)}}
    ),
    produces={},
)
def _add_mask(adata, *, use, out, values):
    if values is None:
        along = 0 if out[0] == "var" and use[0] == "layers" else 1  # varm and varp rows are features
        HANDLER.put(adata, out, _nonzero(adata[ref(use)], along))
        return
    column = pd.Series(adata[ref(use)], copy=False)  # an accessor gives the column's array, not a Series
    possible = column.cat.categories if isinstance(column.dtype, pd.CategoricalDtype) else column.unique()
    values = pd.Index(list(values))
    if len(missing := values[~values.isin(possible)]) > 0:
        raise ValueError(f"{list(use)} has no value {list(missing)}")
    HANDLER.put(adata, out, column.isin(values).to_numpy(dtype=bool, na_value=False))
