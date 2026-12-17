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
from annchain.fields import SameFieldsAs
from annchain.fields.utils import field_is_under_any, format_field
from anndata.acc import AdRef, MapAcc, RefAcc
from fast_array_utils import types as fau

from annchain_anndata._fields import (
    ARRAY_ENCODINGS,
    ARRAY_SLOTS,
    HANDLER,
    accessor,
    field_in,
    is_backed,
    kind,
    path,
)
from annchain_anndata._fields import mask as as_mask
from annchain_anndata._io import AnnDataPaths, _check_write, load, write


def _check_select(axis: str, names: Sequence[str] | None, mask: AdRef | None) -> None:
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
    mask: AdRef | None = None,
    rename: Mapping[str, str] | None = None,
):
    """Optionally rename, then select rows or columns.

    ``rename`` first renames some rows (``axis="obs"``) or columns (``"var"``); ``names`` then uses the new names.
    The rows or columns a boolean ``mask`` field or a ``names`` list picks are kept, in that order, so inputs selected
    with one list line up. Without ``names`` and ``mask``, everything is kept (a pure rename). Indexes with anndata and
    copies the result with ``to_memory(copy=True)``. Renaming a name that is not there, or to a name that then
    repeats, ``names`` that are not there or repeat, and selecting nothing are refused.

    Parameters
    ----------
    axis
        ``obs`` selects rows, ``var`` columns.
    names
        The names to keep, in this order, after ``rename``.
    mask
        A boolean field of ``axis`` that picks what to keep. Give ``names`` or ``mask``, not both.
    rename
        ``{old: new}`` names, applied before selecting.

    Notes
    -----
    Takes fields in memory, lazy or backed. The result is in memory: lazy and backed fields are read, and every field
    is copied, in its dtype.

    Examples
    --------
    - {step: "anndata:select", inputs: {adata: adata}, mask: [obs, expressed]}
    - {step: "anndata:select", inputs: {adata: adata}, axis: var, names: [CD3E, CD4, MS4A1]}
    - {step: "anndata:select", inputs: {adata: adata}, rename: {ctrl_1: control}}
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


def _check_select_fields(keep: list[AdRef | RefAcc | MapAcc] | None, drop: list[AdRef | RefAcc | MapAcc]) -> None:
    kept = None if keep is None else [path(field) for field in keep]
    outside = [format_field(p) for p in map(path, drop) if kept is not None and not field_is_under_any(p, kept)]
    if len(outside) > 0:
        raise ValueError(f"drop names {outside}, which keep does not")


@step(
    "anndata:select_fields",
    reads={"adata": ["keep"]},
    outputs={"selected": SameFieldsAs("adata", drop="drop")},
    validate_params=_check_select_fields,
)
def select_fields(
    adata: ad.AnnData,
    *,
    keep: list[AdRef | RefAcc | MapAcc] | None = None,
    drop: list[AdRef | RefAcc | MapAcc] = [],  # noqa: B006
):
    """The fields ``keep`` names but ``drop`` does not, sharing ``adata``'s arrays.

    End a plan with it to choose what the plan returns. Numpy arrays and SciPy sparse matrices are shared as read-only
    views, so writing to them raises; lazy and backed arrays are shared as they are. obs and var columns are copied,
    and DataFrames, dicts and lists (in obsm or uns) deep-copied, so a change to them in place is lost rather than
    refused.

    Parameters
    ----------
    keep
        The fields to keep; ``None`` keeps every field.
    drop
        Fields of ``keep`` to leave out, such as ``[[layers, null]]`` for all but X.

    Notes
    -----
    Takes fields in memory, lazy or backed, and reads nothing: arrays are not copied, and keep their representation
    and dtype.

    Examples
    --------
    - {step: "anndata:select_fields", inputs: {adata: adata}, keep: [[obsm, pca], [obs]]}
    - {step: "anndata:select_fields", inputs: {adata: adata}, drop: [[layers, null]]}
    """
    dropped = [path(field) for field in drop]
    return HANDLER.select(adata, [f for f in HANDLER.fields(adata) if not field_is_under_any(f, dropped)])


def budget_bytes(budget: Any) -> int:
    """``budget``, a size with units such as ``"256 MiB"``, in bytes; raises unless it is a positive size."""
    try:
        q = pint.Quantity(budget).to_root_units() if isinstance(budget, str) else None
    except Exception:  # noqa: BLE001  # pint's parser raises several kinds
        q = None
    if q is None or q.units != pint.get_application_registry().bit or q.magnitude < 8:
        raise ValueError(f"budget is a size with units, such as '256 MiB', got {budget!r}")
    return int(q.magnitude // 8)


def _check_sort(by: list[AdRef], mask: AdRef | None, target: Path | None, budget: str) -> None:
    budget_bytes(budget)
    columns = [path(column) for column in by]
    if len(columns) == 0 or any(len(f) != 2 for f in columns):
        raise ValueError("by names columns, such as [[obs, batch]]")
    if len({f[0] for f in columns}) != 1 or columns[0][0] not in ("obs", "var"):
        raise ValueError(f"by names columns of one axis, obs or var; got {[list(f) for f in columns]}")
    field_in("mask", mask, (columns[0][0],))
    if target is not None:
        if columns[0][0] != "obs":
            raise ValueError("a sort into a target orders cells: sort by obs columns")
        _check_write(target)


def _order(adata: ad.AnnData, by: list[AdRef], mask: AdRef | None) -> np.ndarray:
    columns = [path(column) for column in by]
    axis = columns[0][0]
    frame = getattr(adata, axis).reset_index(drop=True)
    if mask is not None:
        frame = frame[as_mask(adata, mask)]
        if len(frame) == 0:
            raise ValueError(f"nothing selected along {axis}")
    return frame.sort_values([f[1] for f in columns], kind="stable").index.to_numpy()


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
    by: list[AdRef],
    mask: AdRef | None = None,
    target: OutputPath | None = None,
    budget: str = "256 MiB",
):
    """Stably order cells by obs columns, or features by var columns, keeping ties in input order.

    pandas' stable ``sort_values``: categorical columns sort in category order, missing values last. Only the rows (or
    columns) of the boolean ``mask`` are kept, as ``anndata:select`` then ``anndata:sort`` would; a mask selecting
    nothing is refused. With ``target``, the cells are written to that zarr store, as ``anndata:write`` writes, and
    read back with every array backed, for data larger than memory: only obs is sorted in memory, and X, the layers and
    obsm are copied a block of cells at a time, each block of a backed array about ``budget`` per dask thread. A block
    is ``budget`` / bytes per row rows, at least 1; a CSR row counts its average stored data and indices. obsp is
    permuted in memory. The result holds the same values with or without ``target``.

    Parameters
    ----------
    by
        Columns of one axis, such as ``[[obs, batch], [obs, time]]``: obs columns order the cells, var columns the
        features.
    mask
        A boolean column of the same axis; only its true rows (columns) are kept.
    target
        A new zarr store, not an ``.h5ad`` file, to sort the cells into; ``by`` are then obs columns.
    budget
        With ``target``, about how many bytes a block of a backed array takes: a size with units, parsed with pint.
        Without ``target``, ``budget`` is unused.

    Notes
    -----
    Without ``target``, takes fields in memory, lazy or backed, and the result is in memory: lazy and backed fields
    are read. With ``target``, X, the layers and obsm are in memory or backed (dense or CSR); lazy X, layers and obsm
    are refused (load them backed); obsp must be in memory. A backed array is read a block of rows at a time, so it is
    never in memory whole, and the result is backed. Dtypes are kept.

    Examples
    --------
    - {step: "anndata:sort", inputs: {adata: adata}, by: [[obs, batch], [obs, time]]}
    - {step: "anndata:sort", inputs: {adata: adata}, by: [[obs, drug]], mask: [obs, expressed], target: sorted.zarr, budget: "512 MiB"}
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
        return _select_axis(adata, path(by[0])[0], rows)
    write.fn(_take_rows(adata, rows, budget_bytes(budget)), target=target)
    stored = AnnDataPaths(target.path)
    arrays = [
        accessor(f) for f, w in stored.listed.where.items() if f[0] in ARRAY_SLOTS and w.encoding in ARRAY_ENCODINGS
    ]
    return load.fn(stored, fields=None, lazy=[], backed=arrays)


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

    anndata's ``concat``, with ``merge="same"`` and ``uns_merge="same"``: a var column, varm, varp or uns entry is kept
    only if every member has it, with the same value. ``join="inner"`` keeps the variables and fields every member
    has, ``"outer"`` all of them; ``index_unique`` joins a row's name and its member's key to make the names unique.
    Without it, names repeated across members are refused.

    Parameters
    ----------
    label
        The obs column naming each row's member.
    join
        ``inner`` keeps what every member has, ``outer`` everything.
    index_unique
        A separator joining a row's name and its member's key, such as ``"-"``.

    Notes
    -----
    Arrays are in memory or lazy: backed members are refused. The members' arrays are concatenated into new ones, as
    anndata's ``concat`` does for each representation.

    Examples
    --------
    - {step: "anndata:concat", inputs: {parts: {plate1: p1, plate2: p2}}, label: plate, index_unique: "-"}
    - {step: "anndata:concat", inputs: {parts: {ctrl: c, treated: t}}, join: outer}
    """
    backed = [format_field((k, *f)) for k, p in parts.items() for f, x in HANDLER.fields(p).items() if is_backed(x)]
    if len(backed) > 0:
        raise TypeError(f"{backed} are backed; concat takes members in memory or lazy")
    names = pd.Index(np.concatenate([p.obs_names for p in parts.values()]))
    if index_unique is None and not names.is_unique:
        repeated = list(names[names.duplicated()].unique()[:3])
        raise ValueError(f"obs names repeat across parts, e.g. {repeated}; make them unique with index_unique='-'")
    return ad.concat(parts, label=label, join=join, index_unique=index_unique, merge="same", uns_merge="same")
