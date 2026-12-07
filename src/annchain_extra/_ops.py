"""Steps that read fields into memory."""

from __future__ import annotations

import anndata as ad
from annchain import implementation, step
from annchain.fields import ALL_FIELDS, Field, same_fields_as
from fast_array_utils import types as fau

from annchain_extra._fields import ARRAY_SLOTS, HANDLER, READ_FORMS, check_out_fits_use, get, one


@step(
    "anndata:materialize",
    default="anndata",
    reads={"adata": [ALL_FIELDS]},
    outputs={"materialized": same_fields_as("adata")},
)
def materialize(adata: ad.AnnData):
    """The whole object as a new AnnData in memory: lazy and backed fields are read."""


@implementation(materialize, name="anndata", accepts={}, produces={})
def _materialize(adata):
    return adata.to_memory(copy=True)


FORMS = {forms[0]: forms for forms in READ_FORMS.values()}
"""A form in memory -> the forms it is read from: itself, lazy and backed."""


def _check_materialized(p) -> None:
    one(p, "use", "out")
    check_out_fits_use(p, "use", "out")
    if p["form"] not in FORMS:
        raise ValueError(f"form is one of {tuple(FORMS)}, not {p['form']!r}")
    if p["out"][0] not in ARRAY_SLOTS:
        raise ValueError("out is an array field")


@step(
    "anndata:add_materialized",
    default="anndata",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_materialized,
)
def add_materialized(adata: ad.AnnData, *, use: Field, out: Field, form: str):
    """``use`` read into memory as ``out``, in ``form``: the same layout and dtype."""


@implementation(
    add_materialized,
    name="anndata",
    accepts=lambda p: {"adata": {"use": FORMS[p["form"]]}},
    produces=lambda p, inputs: {"adata": {"out": p["form"]}},
)
def _add_materialized(adata, *, use, out, form):
    value = get(adata, use)
    if isinstance(value, fau.DaskArray):
        value = value.compute()
    elif isinstance(value, fau.CSDataset):
        value = value.to_memory()
    elif isinstance(value, fau.ZarrArray):
        value = value[...]
    else:  # in memory already, a read-only view of ``use``
        value = value.copy()
    HANDLER.put(adata, out, value)
