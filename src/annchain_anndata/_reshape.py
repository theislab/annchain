"""Steps that reshape: their output is a new AnnData, and the input stays as it was."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import anndata as ad
import dask
import dask.array as da
import numpy as np
import pandas as pd
import scipy.sparse as sp
import zarr
from annchain import OutputPath, implementation, step
from annchain.fields import ALL_FIELDS, Field, same_fields_as

from annchain_anndata._fields import (
    ARRAY_FORMS_IN_MEMORY,
    ARRAY_FORMS_LAZY,
    ARRAY_SLOTS,
    BACKED_BY_ROWS,
    BLOCK_ROWS,
    READ_FORMS,
    field_in,
    in_memory,
    is_backed,
)
from annchain_anndata._fields import mask as as_mask
from annchain_anndata._io import AnnDataPaths, _check_write, _load, _write


def _check_select(p) -> None:
    if p["axis"] not in ("obs", "var"):
        raise ValueError(f"axis is obs or var, not {p['axis']!r}")
    if isinstance(p["names"], str):
        raise TypeError(f"names is a list of names, e.g. [{p['names']!r}]")
    if p["names"] is not None and p["mask"] is not None:
        raise TypeError("give names or mask, not both")
    field_in(p, "mask", (p["axis"],))


@step(
    "anndata:select",
    default="anndata",
    reads={"adata": [ALL_FIELDS, "mask"]},
    outputs={"selected": same_fields_as("adata")},
    validate_params=_check_select,
)
def select(
    adata: ad.AnnData,
    *,
    axis: str = "obs",
    names: Sequence[str] | None = None,
    mask: Field | None = None,
    rename: Mapping[str, str] | None = None,
):
    """Optionally rename, then select rows or columns.

    ``rename`` first renames some rows (``axis="obs"``) or columns (``"var"``); ``names`` then uses the new names.
    The rows or columns a boolean ``mask`` field or a ``names`` list picks are kept, in that order, so inputs selected
    with one list line up. Without ``names`` and ``mask``, everything is kept (a pure rename). The result is in
    memory: lazy and backed fields are read.
    """


def _select_axis(adata: ad.AnnData, axis: str, indexer) -> ad.AnnData:
    return (adata[indexer] if axis == "obs" else adata[:, indexer]).to_memory(copy=True)


@implementation(select, name="anndata", accepts={}, produces=in_memory("adata", "selected"))
def _select(adata, *, axis, names, mask: Field | None, rename):
    index: pd.Index = getattr(adata, f"{axis}_names")
    if rename is not None and len(rename) > 0:
        if unknown := sorted(set(rename) - set(index)):
            raise KeyError(f"rename names {unknown}, which are not {axis} names")
        index = index.map(lambda n: rename.get(n, n))
        if repeats := sorted(set(index[index.duplicated()]) & set(rename.values())):
            raise ValueError(f"rename makes {axis} names repeat: {repeats}")
    keep: Any
    if mask is not None:
        keep = np.flatnonzero(as_mask(adata, mask))  # positions: names may repeat
    elif names is not None:
        wanted = pd.Index([str(n) for n in names])
        if len(missing := wanted.difference(index)):
            raise KeyError(f"{len(missing)} {axis} names are not there, e.g. {list(missing[:3])}")
        if wanted.has_duplicates:
            raise ValueError("names repeat")
        keep = index.get_indexer(wanted)
    else:
        keep = np.arange(len(index))
    if len(keep) == 0:
        raise ValueError(f"nothing selected along {axis}")
    out = _select_axis(adata, axis, keep)
    setattr(out, f"{axis}_names", index[keep])
    return out


def _check_sort(p) -> None:
    by = p["by"]
    if len(by) == 0 or any(len(f) != 2 for f in by):
        raise ValueError("by names columns, such as [[obs, batch]]")
    if len({f[0] for f in by}) != 1 or by[0][0] not in ("obs", "var"):
        raise ValueError(f"by names columns of one axis, obs or var; got {[list(f) for f in by]}")
    field_in(p, "mask", (by[0][0],))
    if p["target"] is not None:
        if by[0][0] != "obs":
            raise ValueError("a sort into a target orders cells: sort by obs columns")
        _check_write(p)


@step(
    "anndata:sort",
    default="pandas",
    reads={"adata": [ALL_FIELDS, "by", "mask"]},
    outputs={"sorted": same_fields_as("adata")},
    validate_params=_check_sort,
)
def sort(adata: ad.AnnData, *, by: list[Field], mask: Field | None = None, target: OutputPath | None = None):
    """Stably order cells by obs columns, or features by var columns, keeping ties in input order.

    Categorical columns sort in category order, missing values last. Only the rows (or columns) of the boolean ``mask``
    are kept. The result is in memory; with ``target``, the cells are written to that zarr store and read back backed,
    for data larger than memory: only obs is sorted in memory, and X, the layers and obsm, in memory or backed (dense
    or CSR), are copied ``BLOCK_ROWS`` cells at a time. Lazy X, layers and obsm are then refused (load them backed);
    obsp must be in memory.
    """


def _order(adata: ad.AnnData, by: list[Field], mask: Field | None) -> np.ndarray:
    axis = by[0][0]
    frame = getattr(adata, axis).reset_index(drop=True)
    if mask is not None:
        frame = frame[as_mask(adata, mask)]
    if mask is not None and len(frame) == 0:
        raise ValueError(f"nothing selected along {axis}")
    return frame.sort_values([f[1] for f in by], kind="stable").index.to_numpy()


TO_BACKED = {form: forms[2] for forms in READ_FORMS.values() for form in forms}
"""A form -> that of the same layout read backed."""
STREAMED = (*ARRAY_FORMS_IN_MEMORY, *BACKED_BY_ROWS)


def _sort_accepts(p) -> dict:
    if p["target"] is None:
        return {}
    return {
        "adata": {("layers",): STREAMED, ("obsm",): (*STREAMED, "anndata:dataframe"), ("obsp",): ARRAY_FORMS_IN_MEMORY}
    }


def _sort_produces(p, inputs) -> dict:
    if p["target"] is None:
        return in_memory("adata", "sorted")(p, inputs)
    backed = {}
    for f, forms in inputs["adata"].items():  # the fields _sort opens backed; forms is None when unknown
        if f[0] in ARRAY_SLOTS and forms is not None and len(forms) > 0 and all(i in TO_BACKED for i in forms):
            backed[f] = tuple(dict.fromkeys(TO_BACKED[i] for i in forms))
    return {"sorted": backed}


@implementation(sort, name="pandas", accepts=_sort_accepts, produces=_sort_produces)
def _sort(adata, *, by, mask, target):
    rows = _order(adata, by, mask)
    if target is None:
        return _select_axis(adata, by[0][0], rows)
    _write(_rows(adata, rows), target=target, fields=[ALL_FIELDS])
    stored = AnnDataPaths(target.path)
    arrays = tuple(f for f, w in stored.listed.where.items() if f[0] in ARRAY_SLOTS and w.encoding in READ_FORMS)
    return _load(stored, fields=(ALL_FIELDS,), lazy=(), backed=arrays)


def _read_rows(array: Any, rows: np.ndarray) -> Any:
    """``array``'s ``rows``, in that order: one read of them sorted, reordered in memory."""
    up = np.sort(rows)
    block = array.oindex[up] if isinstance(array, zarr.Array) else array[up]
    return block[np.searchsorted(up, rows)]


def _take(array: Any, rows: np.ndarray) -> Any:
    """``array``'s ``rows``: indexed in memory, or, if backed, a dask array of blocks read when it is written."""
    if not is_backed(array):
        return array.iloc[rows] if isinstance(array, pd.DataFrame) else array[rows]
    if isinstance(array, zarr.Array):
        meta = np.empty((0,) * len(array.shape), dtype=array.dtype)
    else:
        meta = sp.csr_matrix((0, 0), dtype=array.dtype)
    blocks = [
        da.from_delayed(
            dask.delayed(_read_rows)(array, part), shape=(len(part), *array.shape[1:]), dtype=array.dtype, meta=meta
        )
        for part in np.split(rows, range(BLOCK_ROWS, len(rows), BLOCK_ROWS))  # equal blocks: regular zarr chunks
    ]
    return da.concatenate(blocks)


def _rows(adata: ad.AnnData, rows: np.ndarray) -> ad.AnnData:
    """``adata``'s ``rows``, in that order; backed arrays become dask arrays read a block at a time when written."""
    return ad.AnnData(
        X=None if adata.X is None else _take(adata.X, rows),
        obs=adata.obs.iloc[rows],
        var=adata.var,
        uns=dict(adata.uns),
        obsm={k: _take(v, rows) for k, v in adata.obsm.items()},
        layers={k: _take(v, rows) for k, v in adata.layers.items() if k is not None},  # None is X
        obsp={k: v[rows][:, rows] for k, v in adata.obsp.items()},
        varm=dict(adata.varm),
        varp=dict(adata.varp),
    )


def _check_concat(p) -> None:
    if p["join"] not in ("inner", "outer"):
        raise ValueError(f"join is inner or outer, not {p['join']!r}")


@step(
    "anndata:concat",
    default="anndata",
    reads={"parts": [ALL_FIELDS]},
    outputs={"adata": (ad.AnnData, [ALL_FIELDS])},
    validate_params=_check_concat,
)
def concat(parts: dict[str, ad.AnnData], *, label: str = "part", join: str = "inner", index_unique: str | None = None):
    """The members stacked along obs, ``obs[label]`` naming each row's member.

    ``join="inner"`` keeps the variables and fields every member has, ``"outer"`` all of them; ``index_unique`` joins
    a row's name and its member's key to make the names unique. Without it, names repeated across members are refused.
    Arrays are in memory or lazy: backed members are refused.
    """


IN_MEMORY_OR_LAZY = (*ARRAY_FORMS_IN_MEMORY, *ARRAY_FORMS_LAZY, "anndata:dataframe")


@implementation(
    concat,
    name="anndata",
    accepts={"parts": {(slot,): IN_MEMORY_OR_LAZY for slot in ARRAY_SLOTS}},
    produces={},
)
def _concat(parts, *, label, join, index_unique):
    names = pd.Index(np.concatenate([p.obs_names for p in parts.values()]))
    if index_unique is None and not names.is_unique:
        repeated = list(names[names.duplicated()].unique()[:3])
        raise ValueError(f"obs names repeat across parts, e.g. {repeated}; make them unique with index_unique='-'")
    return ad.concat(parts, label=label, join=join, index_unique=index_unique, merge="same", uns_merge="same")
