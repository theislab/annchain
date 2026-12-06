"""AnnData as an annchain type: its fields, selected without copying arrays.

A field is :mod:`anndata.acc`'s JSON list: ``["obsm", "pca"]``, ``["layers", null]`` for X, ``["obs", "drug"]`` for a
column. ``["obsm"]`` is every obsm field and ``[]`` the whole object. An acc reference is accepted in Python.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from annchain import Collection, register_form, register_type
from annchain.types import (
    ALL_FIELDS,
    DASK_CSC,
    DASK_CSR,
    DASK_NUMPY,
    NUMPY,
    SCIPY_CSC,
    SCIPY_CSR,
    ZARR_ARRAY,
    Field,
    show,
    within,
)
from fast_array_utils import types as fau

SLOTS = ("obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns")
X: Field = ("layers", None)
RAW_ERROR = "Whole-object reads do not support AnnData.raw. Explicitly remove .raw from a copy to continue."

CPU_ARRAYS = (NUMPY, SCIPY_CSR, SCIPY_CSC)
CSR_DATASET = register_form("anndata:csr-dataset", lambda value: isinstance(value, fau.CSRDataset))
CSC_DATASET = register_form("anndata:csc-dataset", lambda value: isinstance(value, fau.CSCDataset))
READ_FORMS = {
    "array": (NUMPY, DASK_NUMPY, ZARR_ARRAY),
    "csr_matrix": (SCIPY_CSR, DASK_CSR, CSR_DATASET),
    "csc_matrix": (SCIPY_CSC, DASK_CSC, CSC_DATASET),
}
"""Encoding -> its form read into memory, lazy and backed."""


def get(adata: ad.AnnData, f: Field) -> Any:
    return getattr(adata, f[0])[f[1]]  # layers[None] is X


def put(adata: ad.AnnData, f: Field, value: Any) -> None:
    getattr(adata, f[0])[f[1]] = value


def one(p: dict[str, Any], *names: str) -> None:
    """Raise unless each parameter of ``names`` that is given is one field, ``[slot, key]``, not a prefix."""
    for n in names:
        if p.get(n) is not None and len(p[n]) != 2:
            raise ValueError(f"{n} is one field, [slot, key]; got {list(p[n])}")


def mask(adata: ad.AnnData, f: Field) -> np.ndarray:
    """A boolean field as a numpy array; anything else is refused rather than cast."""
    values = np.asarray(get(adata, f))
    if values.dtype != bool:
        raise TypeError(f"{show(f)} is a mask, so boolean; it is {values.dtype} (make one with anndata:add_mask)")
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


class AnnDataFields:
    """The :class:`annchain.Fields` of AnnData."""

    def parse(self, f: Any) -> Field:
        if isinstance(f, str):
            raise TypeError(f"fields are JSON lists, e.g. [obsm, pca] or [layers, null] for X; got the string {f!r}")
        if not isinstance(f, list | tuple):
            from anndata.acc import A

            f = A.to_json(f)  # a reference into part of an element is refused below, not widened
        f = tuple(f)
        if len(f) > 2 or (f and f[0] not in SLOTS) or (len(f) == 2 and f != X and not (isinstance(f[1], str) and f[1])):
            raise ValueError(
                f"not an AnnData field: {list(f)}; [slot, key], slot one of {SLOTS}, key a name or null for X"
            )
        return f

    def fields(self, adata: ad.AnnData) -> dict[Field, Any]:
        out: dict[Field, Any] = {(df, c): getattr(adata, df)[c] for df in ("obs", "var") for c in getattr(adata, df).columns}
        for slot in ("obsm", "varm", "obsp", "varp", "layers", "uns"):
            out |= {(slot, k): v for k, v in getattr(adata, slot).items()}
        return out

    def select(self, adata: ad.AnnData, fields: Iterable[Field]) -> ad.AnnData:
        fields = list(fields)
        if ALL_FIELDS in fields and adata.raw is not None:
            raise ValueError(RAW_ERROR)
        def keep(f: Field) -> bool:
            return any(within(f, s) for s in fields)

        def frame(df: str) -> pd.DataFrame:  # columns at once: one by one fragments a wide frame
            return getattr(adata, df)[[c for c in getattr(adata, df).columns if keep((df, c))]].copy()

        out = ad.AnnData(obs=frame("obs"), var=frame("var"))
        for f, value in self.fields(adata).items():
            if f[0] not in ("obs", "var") and keep(f):
                put(out, f, _read_only(value))
        return out

    def put(self, adata: ad.AnnData, f: Field, element: Any) -> None:
        put(adata, f, element)


register_type(ad.AnnData, name="anndata:anndata", fields=AnnDataFields())
register_type(list[ad.AnnData], name="anndata:list", fields=Collection(list, ad.AnnData))
register_type(dict[str, ad.AnnData], name="anndata:dict", fields=Collection(dict, ad.AnnData))
