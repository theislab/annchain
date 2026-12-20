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
from annchain_core import OutputPath, step
from annchain_core.fields import SameFieldsAs
from annchain_core.fields.utils import field_is_under_any, format_field
from anndata.acc import AdRef, MapAcc, RefAcc
from fast_array_utils import types as fau

from annchain._preflight import representations
from annchain._utils import (
    ARRAY_ENCODINGS,
    ARRAY_SLOTS,
    accessor,
    adata_elements,
    field_in,
    is_backed,
    kind,
    tuple_path,
)
from annchain._utils import mask as as_mask
from annchain.anndata._io import AnnDataPaths, check_write, load_fields, write_store


def _check_select(axis: Literal["obs", "var"], names: Sequence[str] | None, mask: AdRef | None) -> None:
    if axis not in ("obs", "var"):
        raise ValueError(f"axis is obs or var, not {axis!r}")
    if isinstance(names, str):
        raise TypeError(f"names is a list of names, e.g. [{names!r}]")
    if names is not None and mask is not None:
        raise TypeError("give names or mask, not both")
    field_in("mask", mask, (axis,))


def _select_axis(adata: ad.AnnData, axis: str, indexer: np.ndarray) -> ad.AnnData:
    return (adata[indexer] if axis == "obs" else adata[:, indexer]).to_memory(copy=True)


@representations(produces={"selected": "memory"})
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
    axis: Literal["obs", "var"] = "obs",
    names: Sequence[str] | None = None,
    mask: AdRef | None = None,
    rename: Mapping[str, str] | None = None,
):
    """Optionally rename, then select rows or columns.

    ``rename`` first renames some rows (``axis="obs"``) or columns (``"var"``); ``names`` then uses the new names.
    The rows or columns a boolean ``mask`` field or a ``names`` list picks are kept, in that order, so inputs selected
    with one list line up. Without ``names`` and ``mask``, everything is kept (a pure rename). Renaming a name that is not there, or to a name that then
    repeats, ``names`` that are not there or repeat, and selecting nothing are refused.

    Takes fields in memory, lazy or backed; the result is in memory, in their dtypes.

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
    kept = None if keep is None else [tuple_path(field) for field in keep]
    outside = [format_field(p) for p in map(tuple_path, drop) if kept is not None and not field_is_under_any(p, kept)]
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

    Use this step when a later step reads a whole object but should see only a subset of its fields.
    The original object remains available to other steps. Arrays can share storage, including lazy graphs
    and backed data. The result has its own obs and var frames, which can share column storage.

    Parameters
    ----------
    keep
        The fields to keep; ``None`` keeps every field.
    drop
        Fields of ``keep`` to leave out, such as ``[[layers, null]]`` for all but X.

    Examples
    --------
    - {step: "anndata:select_fields", inputs: {adata: adata}, keep: [[obsm, pca], [obs]]}
    - {step: "anndata:select_fields", inputs: {adata: adata}, drop: [[layers, null]]}
    """
    # The handler already gave us a private selection of keep.
    dropped = [tuple_path(field) for field in drop]
    for slot in {f[0] for f in dropped}:
        mapping = getattr(adata, slot)
        for key in list(mapping.keys()):
            if field_is_under_any((slot, key), dropped):
                del mapping[key]
    return adata


def budget_bytes(budget: object) -> int:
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
    columns = [tuple_path(column) for column in by]
    if len(columns) == 0 or any(len(f) != 2 for f in columns):
        raise ValueError("by names columns, such as [[obs, batch]]")
    if len({f[0] for f in columns}) != 1 or columns[0][0] not in ("obs", "var"):
        raise ValueError(f"by names columns of one axis, obs or var; got {[list(f) for f in columns]}")
    field_in("mask", mask, (columns[0][0],))
    if target is not None:
        if columns[0][0] != "obs":
            raise ValueError("a sort into a target orders cells: sort by obs columns")
        check_write(target)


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
    read back with every array backed, for data larger than memory. The result holds the same values with or without ``target``.

    Without ``target``, takes fields in memory, lazy or backed, and the result is in memory: lazy and backed fields
    are read. With ``target``, X, the layers and obsm are in memory or backed (dense or CSR); lazy X, layers and obsm
    are refused (load them backed); obsp must be in memory; the result is backed. Dtypes are kept.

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

    Examples
    --------
    - {step: "anndata:sort", inputs: {adata: adata}, by: [[obs, batch], [obs, time]]}
    - {step: "anndata:sort", inputs: {adata: adata}, by: [[obs, drug]], mask: [obs, expressed], target: sorted.zarr, budget: "512 MiB"}
    """
    if target is not None:
        for f, x in adata_elements(adata, ("layers", "obsm", "obsp")):
            if isinstance(x, fau.DaskArray | fau.CSCDataset) or (f[0] == "obsp" and is_backed(x)):
                raise TypeError(
                    f"{format_field(f)} is {kind(x)}; a sort into a target copies X, layers and obsm in memory "
                    "or backed as a dense array or CSR, and obsp in memory"
                )
    columns = [tuple_path(column) for column in by]
    axis = columns[0][0]
    frame = getattr(adata, axis).reset_index(drop=True)
    if mask is not None:
        frame = frame[as_mask(adata, mask)]
        if len(frame) == 0:
            raise ValueError(f"nothing selected along {axis}")
    rows = frame.sort_values([f[1] for f in columns], kind="stable").index.to_numpy()
    if target is None:
        return _select_axis(adata, axis, rows)
    size = budget_bytes(budget)
    taken = ad.AnnData(  # backed arrays become dask arrays, read a block at a time when written
        X=None if adata.X is None else _stream_rows(adata.X, rows, size),
        obs=adata.obs.iloc[rows],
        var=adata.var,
        uns=dict(adata.uns),
        obsm={k: _stream_rows(v, rows, size) for k, v in adata.obsm.items()},
        layers={k: _stream_rows(v, rows, size) for k, v in adata.layers.items() if k is not None},  # None is X
        obsp={k: v[rows][:, rows] for k, v in adata.obsp.items()},  # type: ignore[index, call-overload]
        varm=dict(adata.varm),
        varp=dict(adata.varp),
    )
    write_store(taken, target=target)
    stored = AnnDataPaths(target.path)
    arrays = [
        accessor(f) for f, w in stored.listed.where.items() if f[0] in ARRAY_SLOTS and w.encoding in ARRAY_ENCODINGS
    ]
    return load_fields(stored, fields=None, lazy=[], backed=arrays)


def _stream_rows(array: Any, rows: np.ndarray, budget: int) -> Any:
    """``array``'s ``rows``.

    Indexed in memory, or, if backed, a dask array of blocks of about ``budget`` bytes, read when it is written.
    """
    if not is_backed(array):
        return array.iloc[rows] if isinstance(array, pd.DataFrame) else array[rows]
    dense = isinstance(array, fau.ZarrArray)
    if dense:
        row = int(np.prod(array.shape[1:])) * array.dtype.itemsize
    else:  # stored bytes per row on average: data and indices, from indptr's last entry
        nnz = int(array.group["indptr"][-1])
        row = nnz * (array.dtype.itemsize + array.group["indices"].dtype.itemsize) / max(array.shape[0], 1)
    block_rows = max(1, int(budget // row)) if row > 0 else max(1, array.shape[0])
    meta = np.empty((0,) * len(array.shape), dtype=array.dtype) if dense else sp.csr_matrix((0, 0), dtype=array.dtype)
    read = array.oindex.__getitem__ if dense else array.__getitem__
    blocks = [
        da.from_delayed(dask.delayed(read)(part), shape=(len(part), *array.shape[1:]), dtype=array.dtype, meta=meta)
        for part in np.split(rows, range(block_rows, len(rows), block_rows))  # equal blocks: regular zarr chunks
    ]
    return da.concatenate(blocks)


def _check_concat(fields: list[AdRef | RefAcc], label: str) -> None:
    if not isinstance(label, str) or not label:
        raise ValueError("label must be a nonempty obs column name")
    for field in fields:
        field_in("fields", field, ("obs", "obsm", "layers", "var", "varm", "varp", "uns"))
        if tuple_path(field) == ("obs", label):
            raise ValueError(f"label would overwrite [obs, {label}] in fields")


@representations(accepts={"fields": {"memory", "lazy"}})
@step(
    "anndata:concat",
    reads={"parts": ["fields"]},
    outputs={"adata": (ad.AnnData, ["fields", ("obs", "{label}")])},
    validate_params=_check_concat,
)
def concat(
    parts: dict[str, ad.AnnData],
    *,
    fields: list[AdRef | RefAcc],
    label: str = "part",
    index_unique: str | None = None,
):
    """Stack selected fields along obs and record each row's member in ``obs[label]``.

    Members must have the same var names in the same order. X, layers, obs and obsm stack by row.
    Selected var columns, varm and varp must agree. AnnData merges uns recursively with ``uns_merge="same"``,
    keeping matching entries. A missing result field is an error.

    Arrays can be in memory or lazy. Selected backed arrays are refused.

    Parameters
    ----------
    fields
        Fields to read from every member and keep in the result. Name individual fields such as
        ``[layers, null]`` for X or ``[obs, drug]``. Whole slots and obsp are unsupported.
    label
        New obs column naming each row's member. Must be distinct from the selected columns.
    index_unique
        Separator joining each row's name and member key, such as ``"-"``. Required for repeated names.

    Examples
    --------
    - {step: "anndata:concat", inputs: {parts: {ctrl: c, treated: t}}, fields: [[layers, null]], label: group}
    - {step: "anndata:concat", inputs: {parts: {a: a, b: b}}, fields: [[obs, drug], [obsm, spatial]], index_unique: "-"}
    """
    first = next(iter(parts.values()))
    for key, part in parts.items():
        if not part.var_names.equals(first.var_names):
            raise ValueError(f"{key!r} must have the same var names in the same order as the first member")
        for name, value in part.obsm.items():
            ref = first.obsm[name]
            if isinstance(ref, pd.DataFrame):
                compatible = isinstance(value, pd.DataFrame) and ref.columns.equals(value.columns)
            else:
                compatible = not isinstance(value, pd.DataFrame) and value.shape[1:] == ref.shape[1:]
            if not compatible:
                raise ValueError(f"{key!r} has incompatible dimensions or columns for [obsm, {name}]")
    backed = [format_field((k, *f)) for k, p in parts.items() for f, x in adata_elements(p) if is_backed(x)]
    if len(backed) > 0:
        raise TypeError(f"{backed} are backed; concat takes members in memory or lazy")
    names = pd.Index(np.concatenate([p.obs_names for p in parts.values()]))
    if index_unique is None and not names.is_unique:
        repeated = list(names[names.duplicated()].unique()[:3])
        raise ValueError(f"obs names repeat across parts, e.g. {repeated}; make them unique with index_unique='-'")
    return ad.concat(parts, label=label, index_unique=index_unique, merge="same", uns_merge="same")
