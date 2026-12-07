from __future__ import annotations

from collections.abc import Collection
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from annchain import implementation, step
from annchain.fields import Field
from annchain.fields.utils import format_field

from annchain_extra._fields import HANDLER, get, mask, one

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
    one(p, "out")
    if p["out"][0] != "obs":
        raise ValueError(f"out is an obs field, got {list(p['out'])}")
    if outside := [format_field(f) for f in p["group_by"] if len(f) != 2 or f[0] != "obs"]:
        raise ValueError(f"group_by names obs columns, got {', '.join(outside)}")
    if p["shared"] is not None and (len(p["shared"]) != 2 or p["shared"][0] != "obs"):
        raise ValueError(f"shared is an obs mask, got {format_field(p['shared'])}")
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
    one(p, "use", "out")
    if isinstance(p["values"], str):
        raise TypeError(f"values is a list of values, e.g. [{p['values']!r}]")
    if p["use"][0] not in ("obs", "var") or p["out"][0] != p["use"][0]:
        raise ValueError(
            f"anndata:add_mask reads and writes a column of one axis, obs or var; got {list(p['use'])} -> {list(p['out'])}"
        )


@step(
    "anndata:add_mask",
    default="numpy",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_mask,
)
def add_mask(adata: ad.AnnData, *, use: Field, values: Collection, out: Field):
    """A boolean obs or var field: where ``use`` (a column of the same axis) is one of ``values``."""


@implementation(add_mask, name="numpy", accepts={}, produces={})
def _add_mask(adata, *, use, values, out):
    column = get(adata, use)
    possible = column.cat.categories if isinstance(column.dtype, pd.CategoricalDtype) else column.unique()
    values = pd.Index(list(values))
    if len(missing := values[~values.isin(possible)]) > 0:
        raise ValueError(f"{list(use)} has no value {list(missing)}")
    HANDLER.put(adata, out, column.isin(values).to_numpy(dtype=bool, na_value=False))
