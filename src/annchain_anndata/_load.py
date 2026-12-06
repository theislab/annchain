"""Explicit source loading for plans that start with a path."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from annchain._fields import Field, afield, show
from annchain import View
from annchain import AnnDataPort, TypedPort, implementation, register_implementation, step
from annchain.types import BACKED_ARRAYS, CPU_ARRAYS, PATH_REFERENCE, PathReference


def _selected(fields: Sequence) -> dict[Field, str | None]:
    chosen: dict[Field, str | None] = {}
    for item in fields:
        if isinstance(item, Mapping):
            if set(item) != {"field", "form"} or not isinstance(item["form"], str):
                raise ValueError(f"load_anndata: use {{field, form}} to declare a specific form, got {item!r}")
            field, form = afield(item["field"]), item["form"]
        else:
            field, form = afield(item), None
        if field in chosen:
            raise ValueError(f"load_anndata: {show(field)} is selected more than once")
        chosen[field] = form
    return chosen


def _output_forms(fields: Mapping[Field, str | None], array_forms: tuple[str, ...]) -> dict[Field, tuple[str, ...]]:
    forms: dict[Field, tuple[str, ...]] = {}
    for field, form in fields.items():
        if form is not None:
            if form not in array_forms:
                raise ValueError(f"load_anndata: {show(field)} requests {form!r}, expected one of {array_forms}")
            forms[field] = (form,)
        elif field[0] == "layers":
            forms[field] = array_forms
    return forms


def _load(source: PathReference, fields: Sequence, stores: Sequence[str | Path], array_forms: tuple[str, ...]):
    selected = _selected(fields)
    requirements = {
        field: [("annchain:load_anndata", forms)] for field, forms in _output_forms(selected, array_forms).items()
    }
    view = View(source.path, stores)
    return view._read(selected, modes=view._load_modes(requirements, whole=False))


@step(
    "annchain:load_anndata",
    inputs={"source": TypedPort(PATH_REFERENCE)},
    outputs={"adata": AnnDataPort(fields=[lambda params: _selected(params["fields"])])},
    impl="memory",
)
def load_anndata(source: PathReference, *, fields: Sequence[Any], stores: Sequence[str | Path] = ()):
    """Read selected fields of a Zarr or H5AD AnnData into memory.

    Describe fields by address, or use a mapping with `field` and `form` to require a specific representation.
    The returned AnnData retains both axis indices. Optional `stores` are overlays on the base. The `backed`
    implementation leaves `layers` fields (X included) on disk, as Zarr arrays or sparse datasets; other fields are
    read into memory unless they name a form.
    """
    return _load(source, fields, stores, CPU_ARRAYS)


register_implementation(load_anndata, produces={"adata": lambda p: _output_forms(_selected(p["fields"]), CPU_ARRAYS)})


@implementation(
    load_anndata, name="backed", produces={"adata": lambda p: _output_forms(_selected(p["fields"]), BACKED_ARRAYS)}
)
def _load_backed(source: PathReference, *, fields: Sequence[Any], stores: Sequence[str | Path] = ()):
    return _load(source, fields, stores, BACKED_ARRAYS)
