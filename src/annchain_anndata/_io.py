"""Where AnnData enters and leaves a plan: ``anndata:load`` and ``anndata:write``.

A load reads a base (zarr or ``.h5ad``) and the stores written for it as one AnnData. Each field is read into memory,
``lazy`` (a dask array) or ``backed`` (left on disk: a zarr array or a sparse dataset), and the planner checks that
form against each reader before anything runs. A write writes the fields it reads, with the obs and var names, to a new
zarr store: a later load takes it after its base.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import anndata as ad
import pandas as pd
import zarr
from annchain import InputPaths, OutputPath, implementation, register_type, step
from annchain.fields import ALL_FIELDS, Field, same_fields_as
from annchain.fields.utils import field_is_under, field_is_under_any, fields_under_none, format_field
from anndata.experimental import read_elem_lazy

from annchain_anndata._fields import ARRAY_SLOTS, HANDLER, RAW_ERROR, READ_FORMS, SLOTS

H5 = (".h5ad", ".h5")
MODES = (None, "lazy", "backed")
"""How a field is read, in the order of the forms in ``READ_FORMS``."""


@contextmanager
def zarrs() -> Iterator[None]:
    """Zarrs' codec pipeline, for the arrays opened inside the block (lazy arrays, opened when computed, use zarr's)."""
    with zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}):
        yield


@contextmanager
def _open(path: Path) -> Iterator[Any]:
    """The root group of a store: zarr, or an h5py file for ``.h5ad``."""
    if path.suffix not in H5:
        yield zarr.open_group(path, mode="r")
        return
    import h5py

    with h5py.File(path, "r") as g:
        yield g


def _elements(g: Any) -> dict[Field, Any]:
    out: dict[Field, Any] = {("layers", None): g["X"]} if "X" in g else {}
    for df in ("obs", "var"):
        out |= {(df, c): g[df][c] for c in (g[df].attrs.get("column-order", []) if df in g else [])}
    for slot in SLOTS[2:]:
        out |= {(slot, k): g[slot][k] for k in (g[slot].keys() if slot in g else [])}
    return out


def _names(g: Any, df: str) -> pd.Index:
    key = str(g[df].attrs["_index"])
    with zarrs():
        names = pd.Index(ad.io.read_elem(g[df][key])).astype(str)  # type: ignore[arg-type]  # an index array
    names.name = None if key == "_index" else key  # as anndata's reader names it
    return names


def _length(elem: Any) -> int:
    """An index's length from its metadata: an array, or a nullable or categorical array's values or codes."""
    return elem.shape[0] if hasattr(elem, "shape") else _length(elem["codes" if "codes" in elem else "values"])


def _shape(g: Any) -> tuple[int, ...]:
    """The numbers of obs and var."""
    return tuple(_length(g[df][str(g[df].attrs["_index"])]) for df in ("obs", "var"))


class Stored(NamedTuple):
    """A field of an AnnData on disk: its store and its encoding."""

    path: Path
    encoding: str | None


def _nbytes(elem: Any) -> int:
    """The bytes an element takes in memory, from metadata: its arrays' sizes summed (a sparse matrix's data, indices
    and indptr; a categorical's codes and categories). Variable-length strings count as their pointers only."""
    if hasattr(elem, "nbytes"):  # a zarr array or an h5py dataset
        return int(elem.nbytes)
    return sum(_nbytes(elem[k]) for k in elem)


class _Stores:
    """A base and its stores: each field's store and encoding, from metadata."""

    def __init__(self, source: InputPaths) -> None:
        self.base, *self.stores = source.paths
        with _open(self.base) as g:
            self.has_raw = "raw" in g and g["raw"].attrs.get("encoding-type") != "null"
            self.where = {f: Stored(self.base, e.attrs.get("encoding-type")) for f, e in _elements(g).items()}
            shape = _shape(g)
        for s in self.stores:
            g = zarr.open_group(s, mode="r")
            if (got := _shape(g)) != shape:
                raise ValueError(
                    f"{s} has {got[0]} obs and {got[1]} var; its base {self.base} has {shape[0]} and {shape[1]}"
                )
            for f, e in _elements(g).items():
                if f in self.where:
                    raise ValueError(f"{format_field(f)} is in both {self.where[f][0]} and {s}")
                self.where[f] = Stored(s, e.attrs.get("encoding-type"))

    @functools.cached_property
    def names(self) -> dict[str, pd.Index]:
        """The base's obs and var names, which the loaded AnnData takes."""
        with _open(self.base) as g:
            return {df: _names(g, df) for df in ("obs", "var")}

    def selected(self, fields: Iterable[Field]) -> dict[Field, Stored]:
        fields = tuple(fields)
        if ALL_FIELDS in fields and self.has_raw:
            raise ValueError(RAW_ERROR)
        return {f: w for f, w in self.where.items() if field_is_under_any(f, fields)}


def _mode(f: Field, lazy: tuple[Field, ...], backed: tuple[Field, ...]) -> str | None:
    return "lazy" if field_is_under_any(f, lazy) else "backed" if field_is_under_any(f, backed) else None


class AnnDataPaths(InputPaths):
    """A base (zarr or ``.h5ad``) and the zarr stores written for it, read as one AnnData."""

    @functools.cached_property
    def listed(self) -> _Stores:
        """Each field's store and encoding, read from metadata once."""
        return _Stores(self)


class AnnDataPathsFieldHandler:
    """The fields of a base and its stores, each a :class:`Stored`, from metadata: no obs or var names are read.

    Listing them refuses stores of another shape than the base's and a field in two of them; selecting refuses a whole
    read of a base with ``.raw``.
    """

    parse = HANDLER.parse

    def fields(self, paths: AnnDataPaths) -> dict[Field, Stored]:
        return paths.listed.where

    def select(self, paths: AnnDataPaths, fields: Iterable[Field]) -> AnnDataPaths:
        paths.listed.selected(fields)
        return paths


register_type(AnnDataPaths, name="anndata:paths", handler=AnnDataPathsFieldHandler())


def memory_size(
    source: str | Path | Iterable[str | Path],
    fields: Iterable[Any] = (ALL_FIELDS,),
    *,
    lazy: Iterable[Any] = (),
    backed: Iterable[Any] = (),
) -> int:
    """Bytes that ``anndata:load`` with these ``fields``, ``lazy`` and ``backed`` reads into memory, from metadata.

    ``source`` is the load's: a base and its stores. Fields read lazy or backed count nothing; obs and var names are
    not counted, and strings count as their pointers only, so it is a lower bound. A project decides with it before
    anything runs, e.g. to write a store and train from it above a limit.
    """
    fields, lazy, backed = (tuple(map(HANDLER.parse, fs)) for fs in (fields, lazy, backed))
    _check_load({"fields": fields, "lazy": lazy, "backed": backed})
    listed = AnnDataPaths(source).listed
    if len(missing := [format_field(f) for f in fields if len(listed.selected([f])) == 0]) > 0:
        raise KeyError(f"{source} has no {', '.join(missing)}")
    read = [(f, w.path) for f, w in listed.selected(fields).items() if _mode(f, lazy, backed) is None]
    total = 0
    for path in {p for _, p in read}:
        with _open(path) as g:
            elements = _elements(g)
            total += sum(_nbytes(elements[f]) for f, p in read if p == path)
    return total


def _read_forms(p, inputs) -> dict[str, dict[Field, str]]:
    """The loaded fields' forms, from their encodings (a column is a Series); lazy or backed is an array in zarr."""
    out = {}
    for f, stored in inputs["source"].items():
        mode = _mode(f, p["lazy"], p["backed"])
        if f[0] in ("obs", "var"):
            out[f] = "anndata:series"
        elif stored is not None:  # a Stored; None in a store an earlier plan writes
            in_h5ad = stored.path.suffix in H5
            if mode and (in_h5ad or stored.encoding not in READ_FORMS):
                raise ValueError(
                    f"{format_field(f)} is a {stored.encoding} in {'an h5ad file' if in_h5ad else 'a zarr store'}; "
                    f"only arrays in zarr stores can be read {mode}"
                )
            if stored.encoding in READ_FORMS:
                out[f] = READ_FORMS[stored.encoding][MODES.index(mode)]
    return {"adata": out}


def _check_load(p) -> None:
    for name in ("lazy", "backed"):
        if extra := [format_field(f) for f in fields_under_none(p[name], p["fields"])]:
            raise ValueError(f"{name} names {extra}, which are not among the fields loaded")
    if both := [
        format_field(f) for f in p["lazy"] if any(field_is_under(f, b) or field_is_under(b, f) for b in p["backed"])
    ]:
        raise ValueError(f"{both} are both lazy and backed")
    for name in ("lazy", "backed"):
        if frames := [format_field(f) for f in p[name] if not f or f[0] not in ARRAY_SLOTS]:
            raise ValueError(
                f"{name} names {frames}; only arrays (X, layers, obsm, varm, obsp, varp) can be read {name}"
            )


@step(
    "anndata:load",
    default="anndata",
    reads={"source": ["fields"]},
    outputs={"adata": (ad.AnnData, same_fields_as("source"))},
    validate_params=_check_load,
)
def load(
    source: AnnDataPaths,
    *,
    fields: list[Field] = [ALL_FIELDS],  # noqa: B006
    lazy: list[Field] = [],  # noqa: B006
    backed: list[Field] = [],  # noqa: B006
):
    """``fields`` of a base and its stores (``source``: ``[base, *stores]``) as one AnnData.

    Each field is read into memory, or ``lazy`` as a dask array, or ``backed``: left on disk as a zarr array or a
    sparse dataset. Lazy and backed fields are arrays of zarr stores (not of an ``.h5ad`` file). Checking a plan
    compares each store's shape with the base's, from metadata; the names are not compared.
    """


@implementation(load, name="anndata", accepts={}, produces=_read_forms)
def _load(source, *, fields, lazy, backed):
    stores = source.listed
    values: dict[Field, Any] = {}
    by_path: dict[Path, list[Field]] = {}
    for f, (path, _) in stores.selected(fields).items():
        by_path.setdefault(path, []).append(f)
    with zarrs():
        for path, fs in by_path.items():
            with _open(path) as g:
                for f in fs:
                    elem = g["X"] if f == ("layers", None) else g[f[0]][f[1]]
                    mode = _mode(f, lazy, backed)
                    if mode == "lazy":
                        value = read_elem_lazy(elem)
                    elif mode == "backed":
                        value = elem
                        if not isinstance(elem, zarr.Array):
                            value = ad.io.sparse_dataset(elem)
                            for part in ("_indptr", "_indices", "_data"):  # opened on first use: open them under zarrs
                                getattr(value, part)
                    else:
                        value = ad.io.read_elem(elem)
                    values[f] = value
    adata = ad.AnnData(  # columns at once: one by one fragments a wide frame
        **{
            df: pd.DataFrame({f[1]: v for f, v in values.items() if f[0] == df}, index=names)
            for df, names in stores.names.items()
        }
    )
    for f, value in values.items():
        if f[0] not in ("obs", "var"):
            HANDLER.put(adata, f, value)
    return adata


def _check_write(p) -> None:
    if Path(p["target"]).suffix in H5:
        raise ValueError(f"the target is a zarr store, not {Path(p['target']).suffix}: {p['target']}")


@step("anndata:write", default="anndata", reads={"adata": ["fields"]}, validate_params=_check_write)
def write(adata: ad.AnnData, *, target: OutputPath, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """``fields`` of ``adata``, with its obs and var names, as a zarr store: a later load takes it after its base."""


@implementation(write, name="anndata", accepts={}, produces={})
def _write(adata, *, target, fields):
    target.path.mkdir()  # fails if the path exists: a target is never replaced
    with zarrs(), ad.settings.override(auto_shard_zarr_v3=True):
        adata.write_zarr(target.path, convert_strings_to_categoricals=False)  # converting changes adata in place
