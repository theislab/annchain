"""AnnData as an annchain type: its fields, selected without copying arrays.

A field is :mod:`anndata.acc`'s JSON list: ``["obsm", "pca"]``, ``["layers", null]`` for X, ``["obs", "drug"]`` for a
column, ``["uns", "k"]`` for an uns entry (``["uns", ["k"]]`` in :mod:`anndata.acc`). ``["obsm"]`` is every obsm field
and ``[]`` the whole object. In Python, a list or a tuple.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import zarr
from annchain import register_form, register_type
from annchain.fields import ALL_FIELDS, CollectionHandler, Field
from annchain.fields.utils import field_is_under_any, format_field
from anndata.acc import A
from fast_array_utils import types as fau

SLOTS = ("obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns")
RAW_ERROR = "Whole-object reads do not support AnnData.raw. Explicitly remove .raw from a copy to continue."

register_form("anndata:csr-dataset", lambda value: isinstance(value, ad.abc.CSRDataset))
register_form("anndata:csc-dataset", lambda value: isinstance(value, ad.abc.CSCDataset))
register_form("anndata:series", lambda value: isinstance(value, pd.Series))
register_form("anndata:dataframe", lambda value: isinstance(value, pd.DataFrame))
READ_FORMS = {
    "array": ("annchain:numpy", "annchain:dask-numpy", "annchain:zarr-array"),
    "csr_matrix": ("annchain:scipy-csr", "annchain:dask-scipy-csr", "anndata:csr-dataset"),
    "csc_matrix": ("annchain:scipy-csc", "annchain:dask-scipy-csc", "anndata:csc-dataset"),
}
"""Encoding -> its form read into memory, lazy and backed."""
ARRAY_FORMS_IN_MEMORY, ARRAY_FORMS_LAZY, _ = zip(*READ_FORMS.values(), strict=True)
BACKED_BY_ROWS = ("annchain:zarr-array", "anndata:csr-dataset")
"""The backed forms read a block of rows at a time; a CSC dataset would read all of it for every block."""
BLOCK_ROWS = 65536
"""Rows a backed array is read (and written) at a time."""


def is_backed(x: Any) -> bool:
    """Whether ``x`` is an array left on disk: a zarr array or an AnnData sparse dataset."""
    return isinstance(x, zarr.Array | ad.abc.CSRDataset | ad.abc.CSCDataset)


ARRAY_SLOTS = SLOTS[2:-1]
IN_MEMORY = {form: forms[0] for forms in READ_FORMS.values() for form in forms} | {
    "anndata:series": "anndata:series",
    "anndata:dataframe": "anndata:dataframe",
}
"""A form -> that read into memory, as ``AnnData.to_memory`` reads it."""


def in_memory(input_: str, output: str) -> Any:
    """``produces`` of an implementation whose new ``output`` has the fields of ``input_`` read into memory."""

    def produces(p, inputs) -> dict[str, dict[Field, tuple[str, ...]]]:
        out = {}
        for f, forms in inputs[input_].items():
            if forms and all(i in IN_MEMORY for i in forms):  # else unknown until it runs
                out[f] = tuple(dict.fromkeys(IN_MEMORY[i] for i in forms))
        return {output: out}

    return produces


def ref(f: Field) -> Any:
    """The :mod:`anndata.acc` accessor of one field ``[slot, key]``."""
    return A.from_json(["uns", [f[1]]] if f[0] == "uns" else list(f))


def field_in(p: dict[str, Any], name: str, slots: tuple[str, ...] = SLOTS) -> None:
    """Raise unless parameter ``name``, if given, is one field, ``[slot, key]``, of one of ``slots``."""
    f = p.get(name)
    if f is not None and (len(f) != 2 or f[0] not in slots):
        of = "" if slots == SLOTS else f" of {' or '.join(slots)}"
        raise ValueError(f"{name} is one field{of}, [slot, key]; got {list(f)}")


FITS = {"obsm": ("layers", "obsm", "obsp"), "varm": ("varm", "varp")}
"""Slot -> the slots whose fields fit it: an obsm field has a row per cell and any columns; any other slot, its own."""


def check_out_fits_use(p: dict[str, Any], use: str, out: str) -> None:
    """Raise unless a result of the shape of ``use`` fits where ``out`` is."""
    if p[use][0] not in (fits := FITS.get(p[out][0], (p[out][0],))):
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
        if isinstance(f, str):
            raise TypeError(f"fields are JSON lists, e.g. [obsm, pca] or [layers, null] for X; got the string {f!r}")
        if not isinstance(f, list | tuple):
            raise TypeError(f"fields are JSON lists, e.g. [obsm, pca] or [layers, null] for X; got {f!r}")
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
