"""AnnData as an annchain type: its fields, selected without copying arrays.

A field is :mod:`anndata.acc`'s JSON list: ``["obsm", "pca"]``, ``["layers", null]`` for X, ``["obs", "drug"]`` for a
column, ``["uns", "k"]`` for an uns entry (``["uns", ["k"]]`` in :mod:`anndata.acc`). ``["obsm"]`` is every obsm field
and ``[]`` the whole object. In Python, a list or a tuple, or an :mod:`anndata.acc` reference to one field, such as
``A.X``, ``A.layers["k"]`` or ``A.obs["c"]``, which a plan holds as its JSON list.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import zarr
from annchain import register_type
from annchain.fields import ALL_FIELDS, CollectionHandler, Field
from annchain.fields.utils import field_is_under_any, format_field
from anndata.acc import A, AdRef, RefAcc
from fast_array_utils import types as fau

SLOTS = ("obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns")
RAW_ERROR = "Whole-object reads do not support AnnData.raw. Explicitly remove .raw from a copy to continue."

ARRAY_ENCODINGS = ("array", "csr_matrix", "csc_matrix")
"""The encodings of arrays: what a load can read lazy or backed."""
ARRAY_SLOTS = SLOTS[2:-1]


def is_backed(x: Any) -> bool:
    """Whether ``x`` is an array left on disk: a zarr array or an AnnData sparse dataset."""
    return isinstance(x, zarr.Array | ad.abc.CSRDataset | ad.abc.CSCDataset)


def in_memory(*names: str) -> Any:
    """A step's ``check``: the fields of parameters ``names`` are in memory, a numpy array or a SciPy sparse matrix."""

    def check(p, inputs) -> None:
        for name in names:
            x = inputs["adata"].get(p[name])  # None: made by an earlier step, checked again when this one runs
            if x is not None and not isinstance(x, np.ndarray | fau.CSBase):
                raise TypeError(
                    f"{name} {format_field(p[name])} is a {type(x).__name__}; this step takes it in memory "
                    "(read it with anndata:add_materialized)"
                )

    return check


def ref(f: Field) -> Any:
    """The :mod:`anndata.acc` accessor of one field ``[slot, key]``."""
    return A.from_json(["uns", [f[1]]] if f[0] == "uns" else list(f))


def check_block_rows(p: dict[str, Any]) -> None:
    """Raise unless ``block_rows`` is a positive integer."""
    if isinstance(n := p["block_rows"], bool) or not isinstance(n, int | np.integer) or n <= 0:
        raise ValueError(f"block_rows is a positive integer, got {n!r}")


def field_in(p: dict[str, Any], name: str, slots: tuple[str, ...] = SLOTS) -> None:
    """Raise unless parameter ``name``, if given, is one field, ``[slot, key]``, of one of ``slots``."""
    f = p.get(name)
    if f is not None and (len(f) != 2 or f[0] not in slots):
        of = "" if slots == SLOTS else f" of {' or '.join(slots)}"
        raise ValueError(f"{name} is one field{of}, [slot, key]; got {list(f)}")


def check_out_fits_use(p: dict[str, Any], use: str, out: str) -> None:
    """Raise unless a result of the shape of ``use`` fits where ``out`` is."""
    fits = {"obsm": ("layers", "obsm", "obsp"), "varm": ("varm", "varp")}.get(p[out][0], (p[out][0],))
    if p[use][0] not in fits:
        raise ValueError(f"{out} in {p[out][0]} needs {use} in {' or '.join(fits)}, so it fits; got {list(p[use])}")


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
                f = A.to_json(f)
            except TypeError:  # a whole slot, such as A.obs
                raise TypeError(f"an anndata.acc field is one field, such as A.X or A.obs['c']; got {f!r}") from None
            if f[0] == "uns" and len(f) == 2:  # its key path, ["uns", ["k"]]
                f = ["uns", *f[1]]
        if isinstance(f, str):
            raise TypeError(f"fields are JSON lists, e.g. [obsm, pca] or [layers, null] for X; got the string {f!r}")
        if not isinstance(f, list | tuple):
            raise TypeError(f"fields are JSON lists, e.g. [obsm, pca] or [layers, null] for X, or A.X; got {f!r}")
        f = tuple(f)
        if (
            len(f) > 2
            or (f and f[0] not in SLOTS)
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

    def select(self, adata: ad.AnnData, fields: Iterable[Field]) -> ad.AnnData:
        fields = list(fields)
        if ALL_FIELDS in fields and adata.raw is not None:
            raise ValueError(RAW_ERROR)

        def frame(df: str) -> pd.DataFrame:  # columns at once: one by one fragments a wide frame
            return getattr(adata, df)[
                [c for c in getattr(adata, df).columns if field_is_under_any((df, c), fields)]
            ].copy()

        out = ad.AnnData(obs=frame("obs"), var=frame("var"))
        for f, value in self.fields(adata).items():
            if f[0] not in ("obs", "var") and field_is_under_any(f, fields):
                self.put(out, f, _read_only(value))
        return out

    def put(self, adata: ad.AnnData, f: Field, element: Any) -> None:
        adata[ref(f)] = element


HANDLER = AnnDataFieldHandler()
"""The one way to add a field to an AnnData."""
register_type(ad.AnnData, name="anndata:anndata", handler=HANDLER)
register_type(list[ad.AnnData], name="anndata:list", handler=CollectionHandler(list, ad.AnnData))
register_type(dict[str, ad.AnnData], name="anndata:dict", handler=CollectionHandler(dict, ad.AnnData))
