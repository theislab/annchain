"""Steps that reshape: their output is a new AnnData, and the input stays as it was."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import anndata as ad
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pint
import scipy.sparse as sp
from annchain import OutputPath, step
from annchain.fields import Field, SameFieldsAs
from annchain.fields.utils import field_is_under_any, format_field
from fast_array_utils import types as fau

from annchain_anndata._fields import (
    ARRAY_ENCODINGS,
    ARRAY_SLOTS,
    HANDLER,
    field_in,
    is_backed,
    kind,
)
from annchain_anndata._fields import mask as as_mask
from annchain_anndata._io import AnnDataPaths, _check_write, load, write


def _check_select(axis: str, names: Sequence[str] | None, mask: Field | None) -> None:
    if axis not in ("obs", "var"):
        raise ValueError(f"axis is obs or var, not {axis!r}")
    if isinstance(names, str):
        raise TypeError(f"names is a list of names, e.g. [{names!r}]")
    if names is not None and mask is not None:
        raise TypeError("give names or mask, not both")
    field_in("mask", mask, (axis,))


def _select_axis(adata: ad.AnnData, axis: str, indexer) -> ad.AnnData:
    return (adata[indexer] if axis == "obs" else adata[:, indexer]).to_memory(copy=True)


@step(
    "anndata:select",
    reads={"adata": ["mask"]},
    reads_all=("adata",),
    outputs={"selected": SameFieldsAs("adata")},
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
    index: pd.Index = getattr(adata, f"{axis}_names")
    if rename is not None and len(rename) > 0:
        if len(unknown := sorted(set(rename) - set(index))) > 0:
            raise KeyError(f"rename names {unknown}, which are not {axis} names")
        index = index.map(lambda n: rename.get(n, n))
        if len(repeats := sorted(set(index[index.duplicated()]) & set(rename.values()))) > 0:
            raise ValueError(f"rename makes {axis} names repeat: {repeats}")
    keep: Any
    if mask is not None:
        keep = np.flatnonzero(as_mask(adata, mask))  # positions: names may repeat
    elif names is not None:
        wanted = pd.Index([str(n) for n in names])
        if len(missing := wanted.difference(index)) > 0:
            raise KeyError(f"{len(missing)} {axis} names are not there, e.g. {list(missing[:3])}")
        if wanted.has_duplicates:
            raise ValueError("names repeat")
        keep = index.get_indexer(wanted)
    else:
        keep = np.arange(len(index))
    if len(keep) == 0:
        raise ValueError(f"nothing selected along {axis}")
    out = _select_axis(adata, axis, keep)
    if rename is not None and len(rename) > 0:
        setattr(out, f"{axis}_names", index[keep])
    return out


def _check_select_fields(keep: list[Field] | None, drop: list[Field]) -> None:
    if keep is not None and len(outside := [format_field(f) for f in drop if not field_is_under_any(f, keep)]) > 0:
        raise ValueError(f"drop names {outside}, which keep does not")


@step(
    "anndata:select_fields",
    reads={"adata": ["keep"]},
    outputs={"selected": SameFieldsAs("adata", drop="drop")},
    validate_params=_check_select_fields,
)
def select_fields(adata: ad.AnnData, *, keep: list[Field] | None = None, drop: list[Field] = []):  # noqa: B006
    """The fields ``keep`` names (``None``: every field) but ``drop`` does not, sharing ``adata``'s arrays.

    End a plan with it to choose what the plan returns.
    """
    return HANDLER.select(adata, [f for f in HANDLER.fields(adata) if not field_is_under_any(f, drop)])


@step(
    "anndata:collect",
    reads={"parts": ["keep"]},
    outputs={"collected": SameFieldsAs("parts", drop="drop")},
    validate_params=_check_select_fields,
)
def collect(parts: dict[str, ad.AnnData], *, keep: list[Field] | None = None, drop: list[Field] = []):  # noqa: B006
    """Several AnnData as one output of several, each with the fields ``keep`` names but ``drop`` does not.

    End a plan with it to return several AnnData, by member name, as ``anndata:select_fields`` returns one.
    """
    return {
        k: HANDLER.select(a, [f for f in HANDLER.fields(a) if not field_is_under_any(f, drop)])
        for k, a in parts.items()
    }


def budget_bytes(budget: Any) -> int:
    """``budget``, a size with units such as ``"256 MiB"``, in bytes; raises unless it is a positive size."""
    try:
        q = pint.Quantity(budget).to_root_units() if isinstance(budget, str) else None
    except Exception:  # noqa: BLE001  # pint's parser raises several kinds
        q = None
    if q is None or q.units != pint.get_application_registry().bit or q.magnitude < 8:
        raise ValueError(f"budget is a size with units, such as '256 MiB', got {budget!r}")
    return int(q.magnitude // 8)


def _check_sort(by: list[Field], mask: Field | None, target: Path | None, budget: str) -> None:
    budget_bytes(budget)
    if len(by) == 0 or any(len(f) != 2 for f in by):
        raise ValueError("by names columns, such as [[obs, batch]]")
    if len({f[0] for f in by}) != 1 or by[0][0] not in ("obs", "var"):
        raise ValueError(f"by names columns of one axis, obs or var; got {[list(f) for f in by]}")
    field_in("mask", mask, (by[0][0],))
    if target is not None:
        if by[0][0] != "obs":
            raise ValueError("a sort into a target orders cells: sort by obs columns")
        _check_write(target)


def _order(adata: ad.AnnData, by: list[Field], mask: Field | None) -> np.ndarray:
    axis = by[0][0]
    frame = getattr(adata, axis).reset_index(drop=True)
    if mask is not None:
        frame = frame[as_mask(adata, mask)]
        if len(frame) == 0:
            raise ValueError(f"nothing selected along {axis}")
    return frame.sort_values([f[1] for f in by], kind="stable").index.to_numpy()


@step(
    "anndata:sort",
    reads={"adata": ["by", "mask"]},
    reads_all=("adata",),
    outputs={"sorted": SameFieldsAs("adata")},
    validate_params=_check_sort,
)
def sort(
    adata: ad.AnnData,
    *,
    by: list[Field],
    mask: Field | None = None,
    target: OutputPath | None = None,
    budget: str = "256 MiB",
):
    """Stably order cells by obs columns, or features by var columns, keeping ties in input order.

    Categorical columns sort in category order, missing values last. Only the rows (or columns) of the boolean ``mask``
    are kept. The result is in memory; with ``target``, the cells are written to that zarr store and read back backed,
    for data larger than memory: only obs is sorted in memory, and X, the layers and obsm, in memory or backed (dense
    or CSR), are copied a block of cells at a time, each block of a backed array about ``budget`` (a size with units,
    parsed with pint) per dask thread. Lazy X, layers and obsm are then refused (load them backed); obsp must be in
    memory. Without ``target``, ``budget`` is unused.
    """
    if target is not None:
        for f, x in HANDLER.fields(adata).items():
            if f[0] in ("layers", "obsm", "obsp") and (
                isinstance(x, fau.DaskArray | fau.CSCDataset) or (f[0] == "obsp" and is_backed(x))
            ):
                raise TypeError(
                    f"{format_field(f)} is {kind(x)}; a sort into a target copies X, layers and obsm in memory "
                    "or backed as a dense array or CSR, and obsp in memory"
                )
    rows = _order(adata, by, mask)
    if target is None:
        return _select_axis(adata, by[0][0], rows)
    write.fn(_take_rows(adata, rows, budget_bytes(budget)), target=target)
    stored = AnnDataPaths(target.path)
    arrays = tuple(f for f, w in stored.listed.where.items() if f[0] in ARRAY_SLOTS and w.encoding in ARRAY_ENCODINGS)
    return load.fn(stored, fields=None, lazy=(), backed=arrays)


def _read_rows(array: Any, rows: np.ndarray) -> Any:
    """``array``'s ``rows``, in that order."""
    return array.oindex[rows] if isinstance(array, fau.ZarrArray) else array[rows]


def _block_rows(array: Any, budget: int) -> int:
    """How many rows of backed ``array``, dense or CSR, take about ``budget`` bytes; at least 1."""
    if isinstance(array, fau.ZarrArray):
        row = int(np.prod(array.shape[1:])) * array.dtype.itemsize
    else:  # stored bytes per row on average: data and indices, from indptr's last entry
        nnz = int(array.group["indptr"][-1])
        row = nnz * (array.dtype.itemsize + array.group["indices"].dtype.itemsize) / max(array.shape[0], 1)
    return max(1, int(budget // row)) if row > 0 else max(1, array.shape[0])


def _take(array: Any, rows: np.ndarray, budget: int) -> Any:
    """``array``'s ``rows``.

    Indexed in memory, or, if backed, a dask array of blocks of about ``budget`` bytes, read when it is written.
    """
    if not is_backed(array):
        return array.iloc[rows] if isinstance(array, pd.DataFrame) else array[rows]
    block_rows = _block_rows(array, budget)
    dense = isinstance(array, fau.ZarrArray)
    meta = np.empty((0,) * len(array.shape), dtype=array.dtype) if dense else sp.csr_matrix((0, 0), dtype=array.dtype)
    blocks = [
        da.from_delayed(
            dask.delayed(_read_rows)(array, part), shape=(len(part), *array.shape[1:]), dtype=array.dtype, meta=meta
        )
        for part in np.split(rows, range(block_rows, len(rows), block_rows))  # equal blocks: regular zarr chunks
    ]
    return da.concatenate(blocks)


def _take_rows(adata: ad.AnnData, rows: np.ndarray, budget: int) -> ad.AnnData:
    """``adata``'s ``rows``, in that order; backed arrays become dask arrays read a block at a time when written."""
    return ad.AnnData(
        X=None if adata.X is None else _take(adata.X, rows, budget),
        obs=adata.obs.iloc[rows],
        var=adata.var,
        uns=dict(adata.uns),
        obsm={k: _take(v, rows, budget) for k, v in adata.obsm.items()},
        layers={k: _take(v, rows, budget) for k, v in adata.layers.items() if k is not None},  # None is X
        obsp={k: v[rows][:, rows] for k, v in adata.obsp.items()},  # type: ignore[index, call-overload]
        varm=dict(adata.varm),
        varp=dict(adata.varp),
    )


def _check_concat(join: str) -> None:
    if join not in ("inner", "outer"):
        raise ValueError(f"join is inner or outer, not {join!r}")


@step(
    "anndata:concat",
    outputs={"adata": ad.AnnData},  # its fields are known once it runs
    validate_params=_check_concat,
)
def concat(
    parts: dict[str, ad.AnnData],
    *,
    label: str = "part",
    join: Literal["inner", "outer"] = "inner",
    index_unique: str | None = None,
):
    """The members stacked along obs, ``obs[label]`` naming each row's member.

    ``join="inner"`` keeps the variables and fields every member has, ``"outer"`` all of them; ``index_unique`` joins
    a row's name and its member's key to make the names unique. Without it, names repeated across members are refused.
    Arrays are in memory or lazy: backed members are refused.
    """
    backed = [format_field((k, *f)) for k, p in parts.items() for f, x in HANDLER.fields(p).items() if is_backed(x)]
    if len(backed) > 0:
        raise TypeError(f"{backed} are backed; concat takes members in memory or lazy")
    names = pd.Index(np.concatenate([p.obs_names for p in parts.values()]))
    if index_unique is None and not names.is_unique:
        repeated = list(names[names.duplicated()].unique()[:3])
        raise ValueError(f"obs names repeat across parts, e.g. {repeated}; make them unique with index_unique='-'")
    return ad.concat(parts, label=label, join=join, index_unique=index_unique, merge="same", uns_merge="same")
