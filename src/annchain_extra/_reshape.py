"""Steps that reshape: their output is a new AnnData, and the input stays as it was."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from annchain import implementation, step
from annchain.fields import ALL_FIELDS, Field, same_fields_as

from annchain_extra._fields import mask as as_mask
from annchain_extra._fields import one


def _check_axis(axis: str) -> None:
    if axis not in ("obs", "var"):
        raise ValueError(f"axis is obs or var, not {axis!r}")


def _check_select(p) -> None:
    one(p, "mask")
    _check_axis(p["axis"])
    if isinstance(p["names"], str):
        raise TypeError(f"names is a list of names, e.g. [{p['names']!r}]")
    if p["names"] is not None and p["mask"] is not None:
        raise TypeError("give names or mask, not both")
    if p["mask"] is not None and p["mask"][0] != p["axis"]:
        raise ValueError(f"a mask for {p['axis']} is a {p['axis']} field, got {list(p['mask'])}")


@step(
    "anndata:select",
    default="anndata",
    reads={"adata": [ALL_FIELDS, "mask"]},
    outputs={"selected": same_fields_as("adata")},
    check=_check_select,
)
def select(
    adata: ad.AnnData,
    *,
    axis: str = "obs",
    names: Sequence[str] | None = None,
    mask: Field | None = None,
    rename: Mapping[str, str] | None = None,
):
    """Select and optionally rename rows or columns.

    The rows (``axis="obs"``) or columns (``"var"``) a boolean ``mask`` field or a ``names`` list picks, in that
    order, so inputs selected with one list line up. ``rename`` then renames some of them. Without ``names`` and
    ``mask``, everything is kept (a pure rename). The result is in memory: lazy and backed fields are read.
    """


def _select_axis(adata: ad.AnnData, axis: str, indexer) -> ad.AnnData:
    return (adata[indexer] if axis == "obs" else adata[:, indexer]).to_memory(copy=True)


@implementation(select, name="anndata", accepts={}, produces={})
def _select(adata, *, axis, names, mask: Field | None, rename):
    index: pd.Index = getattr(adata, f"{axis}_names")
    keep: Any
    if mask is not None:
        keep = np.flatnonzero(as_mask(adata, mask))  # positions: names may repeat
    elif names is not None:
        keep = pd.Index([str(n) for n in names])
        if len(missing := keep.difference(index)):
            raise KeyError(f"{len(missing)} {axis} names are not there, e.g. {list(missing[:3])}")
        if keep.has_duplicates:
            raise ValueError("names repeat")
    else:
        keep = np.arange(len(index))
    if len(keep) == 0:
        raise ValueError(f"nothing selected along {axis}")
    out = _select_axis(adata, axis, keep)
    if rename is not None and len(rename) > 0:
        current = getattr(out, f"{axis}_names")
        if unknown := sorted(set(rename) - set(current)):
            raise KeyError(f"rename names {unknown}, which are not selected")
        new = current.map(lambda n: rename.get(n, n))
        if new.has_duplicates:
            raise ValueError(f"rename makes {axis} names repeat: {sorted(new[new.duplicated()])}")
        setattr(out, f"{axis}_names", new)
    return out


def _keys(by) -> list[str]:
    return [by] if isinstance(by, str) else list(by)


def _check_sort(p) -> None:
    _check_axis(p["axis"])
    by = p["by"]
    if (
        not isinstance(by, str | list | tuple)
        or len(_keys(by)) == 0
        or not all(isinstance(k, str) and k for k in _keys(by))
    ):
        raise ValueError("by must be a column name or a nonempty list of column names")


@step(
    "anndata:sort",
    default="pandas",
    reads={"adata": [ALL_FIELDS, lambda p: [(p["axis"], k) for k in _keys(p["by"])]]},
    outputs={"sorted": same_fields_as("adata")},
    check=_check_sort,
)
def sort(adata: ad.AnnData, *, by: str | Sequence[str], axis: str = "obs"):
    """Stably order cells or features by metadata columns, preserving ties in source order; the result is in memory."""


@implementation(sort, name="pandas", accepts={}, produces={})
def _sort(adata, *, by, axis):
    frame = getattr(adata, axis).reset_index(drop=True)
    order = frame.sort_values(_keys(by), kind="stable").index.to_numpy()
    return _select_axis(adata, axis, order)


def _check_concat(p) -> None:
    if p["join"] not in ("inner", "outer"):
        raise ValueError(f"join is inner or outer, not {p['join']!r}")


@step(
    "anndata:concat",
    default="anndata",
    reads={"parts": [ALL_FIELDS]},
    outputs={"adata": (ad.AnnData, [ALL_FIELDS])},
    check=_check_concat,
)
def concat(parts: dict[str, ad.AnnData], *, label: str = "part", join: str = "inner", index_unique: str | None = None):
    """The members stacked along obs, ``obs[label]`` naming each row's member.

    ``join="inner"`` keeps the variables and fields every member has, ``"outer"`` all of them; ``index_unique`` joins
    a row's name and its member's key to make the names unique. Without it, names repeated across members are refused.
    Arrays are in memory or lazy: backed members are refused.
    """


IN_MEMORY_OR_LAZY = (
    "annchain:numpy",
    "annchain:scipy-csr",
    "annchain:scipy-csc",
    "annchain:dask-numpy",
    "annchain:dask-scipy-csr",
    "annchain:dask-scipy-csc",
    "anndata:dataframe",
)


@implementation(
    concat,
    name="anndata",
    accepts={"parts": {(slot,): IN_MEMORY_OR_LAZY for slot in ("layers", "obsm", "varm", "obsp", "varp")}},
    produces={},
)
def _concat(parts, *, label, join, index_unique):
    names = pd.Index(np.concatenate([p.obs_names for p in parts.values()]))
    if index_unique is None and not names.is_unique:
        repeated = list(names[names.duplicated()].unique()[:3])
        raise ValueError(f"obs names repeat across parts, e.g. {repeated}; make them unique with index_unique='-'")
    return ad.concat(parts, label=label, join=join, index_unique=index_unique, merge="same", uns_merge="same")
