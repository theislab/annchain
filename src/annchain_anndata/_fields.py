"""AnnData as an annchain type: its fields, selected without copying arrays.

A field is :mod:`anndata.acc`'s JSON list: ``["obsm", "pca"]``, ``["layers", null]`` for X, ``["obs", "drug"]`` for a
column, ``["uns", "k"]`` for an uns entry (``["uns", ["k"]]`` in :mod:`anndata.acc`). ``["obsm"]`` is every obsm field;
every field is ``None``, not a field. In Python, a list or a tuple, or an :mod:`anndata.acc` reference to one field, such as
``A.X``, ``A.layers["k"]`` or ``A.obs["c"]``, which a plan holds as its JSON list.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from annchain import register_type
from annchain.fields import Field
from annchain.fields.utils import field_is_under_any, format_field
from anndata.acc import A, AdAcc, AdRef, DFAcc, GraphAcc, ItemAcc, LayerAcc, MultiAcc, RefAcc
from fast_array_utils import types as fau

SLOTS = ("obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns")
RAW_ERROR = "Whole-object reads do not support AnnData.raw. Explicitly remove .raw from a copy to continue."

ARRAY_ENCODINGS = ("array", "csr_matrix", "csc_matrix")
"""The encodings of arrays: what a load can read lazy or backed."""
ARRAY_SLOTS = SLOTS[2:-1]


def is_backed(x: Any) -> bool:
    """Whether ``x`` is an array left on disk: a zarr array or an AnnData sparse dataset."""
    return isinstance(x, fau.ZarrArray | fau.CSDataset)


def kind(x: Any) -> str:
    """What ``x`` is, for a message: a dask array and a zarr array are both called ``Array``."""
    if isinstance(x, fau.DaskArray):
        return f"lazy, a dask array of {type(x._meta).__name__} blocks"
    return f"backed, a {type(x).__name__}" if is_backed(x) else f"a {type(x).__name__}"


def in_memory(x: object, name: str, f: Field) -> np.ndarray | fau.CSBase:
    """``x``, the element of parameter ``name``, field ``f``, if it is a numpy array or a SciPy sparse matrix; else raise."""
    if not isinstance(x, np.ndarray | fau.CSBase):
        raise TypeError(
            f"{name} {format_field(f)} is {kind(x)}; this step takes it in memory (read it with anndata:add_materialized)"
        )
    return x


def ref(f: Field) -> AdRef | LayerAcc | MultiAcc | GraphAcc | ItemAcc:
    """The :mod:`anndata.acc` accessor of one field ``[slot, key]``."""
    r = A.from_json(["uns", [f[1]]] if f[0] == "uns" else list(f))
    if isinstance(r, DFAcc | AdAcc):  # from_json is typed for every accessor; a field gives none of these
        raise ValueError(f"{format_field(f)} is not one field, [slot, key]")
    return r


def array_ref(f: Field) -> LayerAcc | MultiAcc | GraphAcc:
    """The :mod:`anndata.acc` accessor of one array field: X, a layer, or an obsm, varm, obsp or varp entry."""
    if not isinstance(r := ref(f), LayerAcc | MultiAcc | GraphAcc):
        raise ValueError(f"{format_field(f)} is not an array field")
    return r


def check_block_rows(block_rows: Any) -> None:
    """Raise unless ``block_rows`` is a positive integer."""
    if isinstance(block_rows, bool) or not isinstance(block_rows, int | np.integer) or block_rows <= 0:
        raise ValueError(f"block_rows is a positive integer, got {block_rows!r}")


def field_in(name: str, f: Field | None, slots: tuple[str, ...] = SLOTS) -> None:
    """Raise unless ``f``, parameter ``name``, if given, is one field, ``[slot, key]``, of one of ``slots``."""
    if f is not None and (len(f) != 2 or f[0] not in slots):
        of = "" if slots == SLOTS else f" of {' or '.join(slots)}"
        raise ValueError(f"{name} is one field{of}, [slot, key]; got {list(f)}")


def check_out_fits_use(use: Field, out: Field) -> None:
    """Raise unless a result of the shape of ``use`` fits where ``out`` is."""
    fits = {"obsm": ("layers", "obsm", "obsp"), "varm": ("varm", "varp")}.get(out[0], (out[0],))
    if use[0] not in fits:
        raise ValueError(f"out in {out[0]} needs use in {' or '.join(fits)}, so it fits; got {list(use)}")


def mask(adata: ad.AnnData, f: Field) -> np.ndarray:
    """A boolean field as a numpy array; anything else is refused rather than cast."""
    values = np.asarray(adata[ref(f)])
    if values.dtype != bool:
        raise TypeError(
            f"{format_field(f)} is a mask, so boolean; it is {values.dtype} (make one with anndata:add_mask)"
        )
    return values


def _read_only(value: Any) -> Any:
    """``value`` shared, not copied, but read-only where it is an array; anything else is a copy."""
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    elif isinstance(value, fau.CSBase):
        shared = copy.copy(value)  # the same arrays, index dtypes included, and the same cached flags
        shared.data, shared.indices, shared.indptr = (_read_only(a) for a in (value.data, value.indices, value.indptr))
        value = shared
    elif isinstance(value, pd.DataFrame | pd.Series | dict | list):  # a change in place is lost rather than refused
        value = copy.deepcopy(value)
    return value


class AnnDataFieldHandler:
    """The :class:`annchain.fields.FieldHandler` of AnnData."""

    def parse(self, f: Any) -> Field:
        if isinstance(f, AdRef | RefAcc):
            try:
                f = A.to_json(f)  # type: ignore[arg-type]
            except TypeError:  # a whole slot, such as A.obs
                raise TypeError(f"an anndata.acc field is one field, such as A.X or A.obs['c']; got {f!r}") from None
            if f[0] == "uns" and len(f) == 2:  # its key path, ["uns", ["k"]]
                f = ["uns", *f[1]]
        if not isinstance(f, list | tuple):
            raise TypeError(f"fields are JSON lists, e.g. [obsm, pca] or [layers, null] for X, or A.X; got {f!r}")
        f = tuple(f)
        if (
            not 1 <= len(f) <= 2
            or f[0] not in SLOTS
            or (len(f) == 2 and f != ("layers", None) and not (isinstance(f[1], str) and f[1]))
        ):
            raise ValueError(
                f"not an AnnData field: {list(f)}; [slot, key], slot one of {SLOTS}, key a name or null for X"
            )
        return f

    def fields(self, adata: ad.AnnData) -> dict[Field, Any]:
        out: dict[Field, Any] = {
            (df, c): getattr(adata, df)[c] for df in ("obs", "var") for c in getattr(adata, df).columns
        }
        for slot in SLOTS[2:]:
            out |= {(slot, k): v for k, v in getattr(adata, slot).items()}
        return out

    def select(self, adata: ad.AnnData, fields: Iterable[Field] | None) -> ad.AnnData:
        if fields is None and adata.raw is not None:
            raise ValueError(RAW_ERROR)
        wanted = lambda f: fields is None or field_is_under_any(f, fields)
        fields = None if fields is None else list(fields)

        def frame(df: str) -> pd.DataFrame:  # columns at once: one by one fragments a wide frame
            return getattr(adata, df)[[c for c in getattr(adata, df).columns if wanted((df, c))]].copy()

        out = ad.AnnData(obs=frame("obs"), var=frame("var"))
        for f, value in self.fields(adata).items():
            if f[0] not in ("obs", "var") and wanted(f):
                self.put(out, f, _read_only(value))
        return out

    def put(self, adata: ad.AnnData, f: Field, element: Any) -> None:
        adata[ref(f)] = element


HANDLER = AnnDataFieldHandler()
"""The one way to add a field to an AnnData."""
register_type(ad.AnnData, name="anndata:anndata", handler=HANDLER)
