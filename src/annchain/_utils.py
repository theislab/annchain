"""What the steps of every library share: AnnData as an annchain type, field checks, and fitting on selected rows.

AnnData's fields are :mod:`anndata.acc` accessors, selected without copying arrays.

A plan names a field by its JSON list (``["obsm", "pca"]``, ``["layers", null]`` for X, ``["obsm"]`` for every obsm
field); a step gets its accessor (``A.obsm["pca"]``, ``A.X``, ``A.obsm``).
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from annchain_core import register_type
from annchain_core.fields.utils import format_field
from anndata.acc import A, AdRef, DFAcc, GraphAcc, LayerAcc, MapAcc, MultiAcc, RefAcc
from fast_array_utils import types as fau

SLOTS = ("obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns")
RAW_ERROR = "Whole-object reads do not support AnnData.raw. Explicitly remove .raw from a copy to continue."

ARRAY_ENCODINGS = ("array", "csr_matrix", "csc_matrix")
"""The encodings of arrays: what a load can read lazy or backed."""
ARRAY_SLOTS = SLOTS[2:-1]
WHOLE = {getattr(A, slot): (slot,) for slot in SLOTS}
"""A whole slot's accessor and its path: ``A.obsm`` is ``("obsm",)``, every obsm field."""


def checked(field: list | tuple) -> tuple:
    """``field``, a JSON list, as a tuple path; raise unless it is ``[slot]`` or ``[slot, key]``."""
    field = tuple(field)
    if (
        not 1 <= len(field) <= 2
        or field[0] not in SLOTS
        or (len(field) == 2 and field != ("layers", None) and not (isinstance(field[1], str) and field[1]))
    ):
        raise ValueError(
            f"not an AnnData field: {list(field)}; [slot, key], slot one of {SLOTS}, key a name or null for X"
        )
    return field


def tuple_path(field: AdRef | RefAcc | MapAcc) -> tuple:
    """The tuple path of an accessor: ``A.obsm["pca"]`` is ``("obsm", "pca")``, ``A.X`` is ``("layers", None)``."""
    if isinstance(field, MapAcc | DFAcc) and field in WHOLE:
        return WHOLE[field]
    try:
        json = A.to_json(field)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"not an AnnData field: {field!r}") from None
    if json[0] == "uns" and len(json) == 2 and isinstance(json[1], list):  # A.uns["k"] is [uns, [k]]
        json = ["uns", *json[1]]
    return checked(json)


def accessor(field: tuple) -> AdRef | RefAcc | MapAcc:
    """The accessor of a tuple path: ``("obsm", "pca")`` is ``A.obsm["pca"]``, ``("obsm",)`` is ``A.obsm``."""
    if field == ("layers", None):
        return A.X
    return getattr(A, field[0])[field[1]] if len(field) == 2 else getattr(A, field[0])


def is_backed(x: Any) -> bool:
    """Whether ``x`` is an array left on disk: a zarr array or an AnnData sparse dataset."""
    return isinstance(x, fau.ZarrArray | fau.CSDataset)


def kind(x: Any) -> str:
    """What ``x`` is, for a message: a dask array and a zarr array are both called ``Array``."""
    if isinstance(x, fau.DaskArray):
        return f"lazy, a dask array of {type(x._meta).__name__} blocks"
    return f"backed, a {type(x).__name__}" if is_backed(x) else f"a {type(x).__name__}"


def in_memory(x: object, name: str, field: AdRef | RefAcc) -> np.ndarray | fau.CSBase:
    """``x``, the element of parameter ``name``, ``field``, if it is a numpy array or a SciPy sparse matrix; else raise."""
    if not isinstance(x, np.ndarray | fau.CSBase):
        raise TypeError(
            f"{name} {format_field(tuple_path(field))} is {kind(x)}; this step takes it in memory "
            "(load it without lazy or backed)"
        )
    return x


def check_positive_int(name: str, value: Any) -> None:
    """Raise unless ``value``, parameter ``name``, is a positive integer."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value <= 0:
        raise ValueError(f"{name} is a positive integer, got {value!r}")


def field_in(name: str, field: AdRef | RefAcc | MapAcc | None, slots: tuple[str, ...] = SLOTS) -> None:
    """Raise unless ``field``, parameter ``name``, if given, is one field, ``[slot, key]``, of one of ``slots``."""
    if field is not None and (len(p := tuple_path(field)) != 2 or p[0] not in slots):
        of = "" if slots == SLOTS else f" of {' or '.join(slots)}"
        raise ValueError(f"{name} is one field{of}, [slot, key]; got {list(p)}")


def check_out_fits_use(use: AdRef | RefAcc, out: AdRef | RefAcc) -> None:
    """Raise unless a result of the shape of ``use`` fits where ``out`` is."""
    use_path, out_path = tuple_path(use), tuple_path(out)
    fits = {"obsm": ("layers", "obsm", "obsp"), "varm": ("varm", "varp")}.get(out_path[0], (out_path[0],))
    if use_path[0] not in fits:
        raise ValueError(f"out in {out_path[0]} needs use in {' or '.join(fits)}, so it fits; got {list(use_path)}")


def mask(adata: ad.AnnData, field: AdRef) -> np.ndarray:
    """A boolean field as a numpy array; anything else is refused rather than cast."""
    values = np.asarray(adata[field])
    if values.dtype != bool:
        raise TypeError(f"{format_field(tuple_path(field))} is a mask, so boolean; it is {values.dtype}")
    return values


def _array(a: np.ndarray) -> np.ndarray:
    """Keep NumPy subclasses, except AnnData views whose setters write through the parent."""
    if getattr(a, "_view_args", None) is not None:
        a = a.view(np.ndarray)
    view = copy.deepcopy(a) if a.dtype.hasobject or np.ma.isMaskedArray(a) else a.view()
    view.flags.writeable = False
    return view


def _element(value: Any) -> Any:
    """Share array storage, detaching AnnData view setters and Dask graph assignment."""
    if isinstance(value, np.ndarray):
        return _array(value)
    if isinstance(value, fau.CSBase):
        shared = value.copy() if getattr(value, "_view_args", None) is not None else copy.copy(value)
        shared.data, shared.indices, shared.indptr = (_array(a) for a in (value.data, value.indices, value.indptr))
        return shared
    if isinstance(value, fau.DaskArray | pd.DataFrame | pd.Series):
        return value.copy()
    return value


def adata_fields(adata: ad.AnnData) -> dict[tuple, Any]:
    """The elements of an AnnData keyed by their field paths."""
    out: dict[tuple, Any] = {
        (df, c): getattr(adata, df)[c] for df in ("obs", "var") for c in getattr(adata, df).columns
    }
    for slot in SLOTS[2:]:
        out |= {(slot, k): v for k, v in getattr(adata, slot).items()}
    return out


def project_fields(adata: ad.AnnData, fields: Iterable[tuple] | None) -> ad.AnnData:
    """Build a new AnnData with selected fields, sharing their storage where possible."""
    # AnnData paths are either a slot or a (slot, key) pair.
    paths = None if fields is None else set(fields)
    wanted = lambda f: paths is None or f in paths or f[:1] in paths

    def frame(slot: str) -> pd.DataFrame:
        df = getattr(adata, slot)
        if paths is None or (slot,) in paths:
            return df.copy()
        return df[[c for c in df.columns if wanted((slot, c))]].copy()

    out = ad.AnnData(obs=frame("obs"), var=frame("var"), raw=adata.raw if paths is None else None)
    for slot in SLOTS[2:]:
        for key, value in getattr(adata, slot).items():
            if not wanted((slot, key)):
                continue
            if slot != "uns":
                out[accessor((slot, key))] = _element(value)  # type: ignore[index]
                continue
            # deepcopy handles nested containers and cycles; arrays in it are replaced by shared views
            memo: dict[int, Any] = {}
            seen = set()
            pending = [value]
            while pending:
                item = pending.pop()
                if id(item) in seen:
                    continue
                seen.add(id(item))
                if isinstance(item, dict):
                    pending.extend(item.values())
                elif isinstance(item, list | tuple):
                    pending.extend(item)
                elif isinstance(item, np.ndarray | fau.CSBase | fau.DaskArray) or is_backed(item):
                    memo[id(item)] = _element(item)
            out[accessor((slot, key))] = copy.deepcopy(value, memo)  # type: ignore[index]
    return out


class AnnDataFieldHandler:
    """The :class:`annchain_core.fields.FieldHandler` of AnnData: steps get :mod:`anndata.acc` accessors."""

    field_types = (AdRef, RefAcc, MapAcc)

    def parse(self, field: Any) -> AdRef | RefAcc | MapAcc:
        if isinstance(field, self.field_types):
            tuple_path(field)  # refuses what is not a field or a slot, such as A.obsm["pca"][:, 0]
            return field
        if not isinstance(field, list | tuple):
            raise TypeError(f"fields are JSON lists, e.g. [obsm, pca] or [layers, null] for X, or A.X; got {field!r}")
        return accessor(checked(field))

    def path(self, field: AdRef | RefAcc | MapAcc) -> tuple:
        return tuple_path(field)

    fields = staticmethod(adata_fields)
    project = staticmethod(project_fields)

    def select(self, adata: ad.AnnData, fields: Iterable[tuple] | None) -> ad.AnnData:
        if fields is None and adata.raw is not None:
            raise ValueError(RAW_ERROR)
        return project_fields(adata, fields)

    def put(self, adata: ad.AnnData, field: tuple | AdRef | RefAcc, element: Any) -> None:
        adata[self.parse(field)] = element  # type: ignore[index]


HANDLER = AnnDataFieldHandler()
"""The field handler of ``anndata:anndata``."""
register_type(ad.AnnData, name="anndata:anndata", handler=HANDLER)


def dense(adata: ad.AnnData, use: LayerAcc | MultiAcc | GraphAcc) -> np.ndarray:
    x = in_memory(adata[use], "use", use)
    return np.asarray(x.toarray() if isinstance(x, fau.CSBase) else x, dtype=np.float64)


def check_fit(use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc, mask_obs: AdRef | None) -> None:
    field_in("use", use, ARRAY_SLOTS)
    field_in("out", out, ("layers", "obsm"))
    if tuple_path(out) == ("layers", None):
        raise ValueError("out also names what is fitted in uns, so it is not X")
    field_in("mask_obs", mask_obs, ("obs",))


def check_fit_in_shape(
    use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc, mask_obs: AdRef | None
) -> None:
    check_fit(use, out, mask_obs)
    check_out_fits_use(use, out)


def fitted_rows(adata, mask_obs: AdRef | None) -> np.ndarray:
    rows = np.ones(adata.n_obs, bool) if mask_obs is None else mask(adata, mask_obs)
    if (n := rows.sum()) < 2:
        what = "the data has" if mask_obs is None else f"mask_obs {list(tuple_path(mask_obs))} selects"
        raise ValueError(f"{what} {n} rows; a fit needs at least 2")
    return rows
