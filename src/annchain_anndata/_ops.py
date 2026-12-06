"""Steps that reshape: their output is a new AnnData, and the input stays as it was."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
from fast_array_utils import types as fau

from annchain._fields import Field, get, put
from annchain._fields import mask as as_mask
from annchain import ALL, AnnDataPort, register_implementation, same_as, step
from annchain.types import BACKED_ARRAYS, CPU_ARRAYS, DASK_FORMS


def _check_select(p) -> None:
    if p["axis"] not in ("obs", "var"):
        raise ValueError(f"axis is obs or var, not {p['axis']!r}")
    if p["names"] is not None and p["mask"] is not None:
        raise TypeError("give names or mask, not both")
    if p["mask"] is not None and p["mask"][0] != p["axis"]:
        raise ValueError(f"a mask for {p['axis']} is a {p['axis']} field, got {list(p['mask'])}")


@step(
    "annchain:select",
    inputs={"adata": AnnDataPort(reads=[ALL, "mask"])},
    outputs={"selected": AnnDataPort(fields=same_as("adata"))},
    check=_check_select,
    impl="anndata",
)
def select(
    adata,
    *,
    axis: str = "obs",
    names: Sequence[str] | None = None,
    mask: Field | None = None,
    rename: Mapping[str, str] | None = None,
):
    """Select and optionally rename rows or columns.

    The rows (``axis="obs"``) or columns (``"var"``) a boolean ``mask`` field or a ``names`` list picks, in that
    order, so inputs selected with one list line up. ``rename`` then renames some of them. Without ``names`` and
    ``mask``, everything is kept (a pure rename).
    """
    index: pd.Index = getattr(adata, f"{axis}_names")
    if mask is not None:
        keep: pd.Index = index[as_mask(adata, mask)]
    elif names is not None:
        keep = pd.Index([str(n) for n in names])
        if len(missing := keep.difference(index)):
            raise KeyError(f"{len(missing)} {axis} names are not there, e.g. {list(missing[:3])}")
        if keep.has_duplicates:
            raise ValueError("names repeat")
    else:
        keep = index
    if not len(keep):
        raise ValueError(f"nothing selected along {axis}")
    out = _select_axis(adata, axis, keep)
    if rename:
        current = getattr(out, f"{axis}_names")
        if unknown := sorted(set(rename) - set(current)):
            raise KeyError(f"rename names {unknown}, which are not selected")
        new = current.map(lambda n: rename.get(n, n))
        if new.has_duplicates:
            raise ValueError(f"rename makes {axis} names repeat: {sorted(new[new.duplicated()])}")
        setattr(out, f"{axis}_names", new)
    return out


def _select_axis(adata, axis, indexer):
    return (adata[indexer] if axis == "obs" else adata[:, indexer]).to_memory(copy=True)


def _sort_fields(params):
    axis, by = params["axis"], params["by"]
    if axis not in ("obs", "var"):
        raise ValueError(f"axis must be obs or var, got {axis!r}")
    keys = [by] if isinstance(by, str) else by
    if not isinstance(keys, (list, tuple)) or not keys or not all(isinstance(k, str) and k for k in keys):
        raise ValueError("by must be a column name or a nonempty list of column names")
    return [(axis, key) for key in keys]


@step(
    "annchain:sort",
    inputs={"adata": AnnDataPort(reads=[ALL, _sort_fields])},
    outputs={"sorted": AnnDataPort(fields=same_as("adata"))},
    impl="anndata",
)
def sort(adata, *, by: str | Sequence[str], axis: str = "obs"):
    """Stably order cells or features by metadata columns, preserving ties in source order."""
    frame = getattr(adata, axis).reset_index(drop=True)
    order = frame.sort_values(list(by) if not isinstance(by, str) else by, kind="stable").index.to_numpy()
    return _select_axis(adata, axis, order)


@step(
    "annchain:materialize",
    inputs={"adata": AnnDataPort(reads=ALL)},
    outputs={"materialized": AnnDataPort(fields=same_as("adata"))},
    impl="anndata",
)
def materialize(adata):
    """The whole object as a new AnnData: written whole, not as an output store."""
    return adata.to_memory()  # computes Dask fields; the whole-object read already copied the rest


_MATERIALIZE_FROM = {forms[0]: forms for forms in zip(CPU_ARRAYS, DASK_FORMS, BACKED_ARRAYS, strict=True)}


def _check_materialized(p) -> None:
    if p["form"] not in _MATERIALIZE_FROM:
        raise ValueError(f"add_materialized: form must be one of {tuple(_MATERIALIZE_FROM)}")
    if p["out"][0] not in ("layers", "obsm", "varm", "obsp", "varp"):
        raise ValueError("add_materialized: out must be an array field")


@step(
    "annchain:add_materialized",
    inputs={"adata": AnnDataPort(reads=["use"])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    check=_check_materialized,
    impl="anndata",
)
def add_materialized(adata, *, use: Field, out: Field, form: str) -> None:
    """Load one array into memory as a new field, preserving its layout and dtype."""
    value = get(adata, use)
    if isinstance(value, fau.DaskArray):
        value = value.compute()
    elif isinstance(value, fau.CSDataset):
        value = value.to_memory()
    elif isinstance(value, fau.ZarrArray):
        value = value[...]
    put(adata, out, value)


register_implementation(
    add_materialized,
    accepts={"adata": lambda p: {p["use"]: _MATERIALIZE_FROM[p["form"]]}},
    produces={"adata": lambda p: {p["out"]: p["form"]}},
)
