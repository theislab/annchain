"""Where AnnData enters and leaves a plan: ``anndata:load`` and ``anndata:write``.

A load reads a base (zarr or ``.h5ad``) and the stores written for it as one AnnData. Each field is read into memory,
``lazy`` (a dask array) or ``backed`` (left on disk: a zarr array or a sparse dataset), and the planner checks that
form against each reader before anything runs. A write writes the fields it reads, with the obs and var names, to a new
zarr store: a later load takes it after its base.
"""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import anndata as ad
import pandas as pd
import zarr
from annchain import InputPaths, OutputPath, implementation, register_form, register_type, step
from annchain.fields import ALL_FIELDS, Field, same_fields_as
from annchain.fields.utils import field_is_under, field_is_under_any, fields_under_none, format_field
from anndata.experimental import read_elem_lazy

from annchain_extra._fields import HANDLER, RAW_ERROR, READ_FORMS

ATTR = "annchain"
"""Attrs key of a written store: ``{base}``, the hash of the obs and var names it was written for."""
H5 = (".h5ad", ".h5")
MODES = (None, "lazy", "backed")
"""How a field is read, in the order of the forms in ``READ_FORMS``."""


@contextmanager
def zarrs() -> Iterator[None]:
    """Zarrs' codec pipeline, for the reads and writes inside the block (lazy and backed arrays read later use zarr's)."""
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
    for slot in ("obsm", "varm", "obsp", "varp", "layers", "uns"):
        out |= {(slot, k): g[slot][k] for k in (g[slot].keys() if slot in g else [])}
    return out


def _names(g: Any, df: str) -> pd.Index:
    key = str(g[df].attrs["_index"])
    with zarrs():
        names = pd.Index(ad.io.read_elem(g[df][key])).astype(str)  # type: ignore[arg-type]  # an index array
    names.name = None if key == "_index" else key  # as anndata's reader names it
    return names


def base_hash(obs_names: pd.Index, var_names: pd.Index, chunk: int = 1_000_000) -> str:
    """Stores only combine with the base whose obs and var names they were written for.

    The names are hashed ``chunk`` at a time, never joined into one string.
    """
    h = hashlib.sha256()
    for n in (obs_names, var_names):
        for i in range(0, len(n), chunk):
            h.update((b"\0" if i else b"") + "\0".join(n[i : i + chunk]).encode())
        h.update(b"\1")
    return h.hexdigest()[:16]


def _length(elem: Any) -> int:
    """An index's length from its metadata: an array, or a nullable or categorical array's values or codes."""
    return elem.shape[0] if hasattr(elem, "shape") else _length(elem["codes" if "codes" in elem else "values"])


def _shape(g: Any) -> tuple[int, int]:
    """The numbers of obs and var."""
    return _length(g["obs"][str(g["obs"].attrs["_index"])]), _length(g["var"][str(g["var"].attrs["_index"])])


class Stored(NamedTuple):
    """A field of an AnnData on disk: its store and its encoding."""

    path: Path
    encoding: str | None


def _is_stored(container: str, encoding: str, value: Any) -> bool:
    return (
        isinstance(value, Stored) and value.encoding == encoding and (value.path.suffix in H5) == (container == "h5ad")
    )


STORED_FORMS = {
    (container, encoding): register_form(
        f"anndata:{container}-{encoding.replace('_', '-')}", functools.partial(_is_stored, container, encoding)
    )
    for container in ("zarr", "h5ad")
    for encoding in READ_FORMS
}
"""(container, encoding) -> the form of a field stored so."""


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
            if _shape(g) != shape:
                raise ValueError(
                    f"{s} has {_shape(g)[0]} obs and {_shape(g)[1]} var; its base {self.base} has {shape[0]} and "
                    f"{shape[1]}"
                )
            for f, e in _elements(g).items():
                if f in self.where:
                    raise ValueError(f"{format_field(f)} is in both {self.where[f][0]} and {s}")
                self.where[f] = Stored(s, e.attrs.get("encoding-type"))

    @functools.cached_property
    def names(self) -> dict[str, pd.Index]:
        """The obs and var names: read only by the load itself, not to check a plan."""
        with _open(self.base) as g:
            return {df: _names(g, df) for df in ("obs", "var")}

    def check_names(self) -> None:
        """Refuse a store written for other obs or var names than the base's, such as the same cells reordered."""
        if len(self.stores) == 0:
            return
        hash_ = base_hash(self.names["obs"], self.names["var"])
        for s in self.stores:
            meta: Any = zarr.open_group(s, mode="r").attrs.get(ATTR, {})
            if meta.get("base") != hash_:
                raise ValueError(f"{s} was not written for {self.base} (its obs or var names differ)")

    def selected(self, fields: Iterable[Field]) -> dict[Field, Stored]:
        fields = tuple(fields)
        if ALL_FIELDS in fields and self.has_raw:
            raise ValueError(RAW_ERROR)
        return {f: w for f, w in self.where.items() if field_is_under_any(f, fields)}


def _mode(f: Field, lazy: tuple[Field, ...], backed: tuple[Field, ...]) -> str | None:
    return "lazy" if field_is_under_any(f, lazy) else "backed" if field_is_under_any(f, backed) else None


class AnnDataPaths(InputPaths):
    """A base (zarr or ``.h5ad``) and the zarr stores written for it, read as one AnnData."""


class AnnDataPathsFieldHandler:
    """The fields of a base and its stores, each a :class:`Stored`, from metadata: no obs or var names are read.

    Listing them refuses stores of another shape than the base's and a field in two of them; selecting refuses a whole
    read of a base with ``.raw``.
    """

    parse = HANDLER.parse

    def fields(self, paths: AnnDataPaths) -> dict[Field, Stored]:
        return _Stores(paths).where

    def select(self, paths: AnnDataPaths, fields: Iterable[Field]) -> AnnDataPaths:
        _Stores(paths).selected(fields)
        return paths

    def put(self, paths: AnnDataPaths, f: Field, element: Any) -> None:
        raise TypeError("stores are not changed in place; write a new one")


register_type(AnnDataPaths, name="anndata:paths", handler=AnnDataPathsFieldHandler())


def _read_forms(p, inputs) -> dict[str, dict[Field, str]]:
    """The loaded fields' forms, from their encodings (a column is a Series); lazy or backed is an array in zarr."""
    out = {}
    for f, forms in inputs["source"].items():
        mode = _mode(f, p["lazy"], p["backed"])
        if f[0] in ("obs", "var"):
            out[f] = "anndata:series"
        elif forms is not None:
            stored = next((k for k, form in STORED_FORMS.items() if form in forms), None)
            if mode and (stored is None or stored[0] != "zarr"):
                raise ValueError(
                    f"{format_field(f)} is {', '.join(forms)}; only arrays in zarr stores can be read {mode}"
                )
            if stored is not None:
                out[f] = READ_FORMS[stored[1]][MODES.index(mode)]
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
        if frames := [format_field(f) for f in p[name] if f[:1] in ((), ("obs",), ("var",), ("uns",))]:
            raise ValueError(
                f"{name} names {frames}; only arrays (X, layers, obsm, varm, obsp, varp) can be read {name}"
            )


@step(
    "anndata:load",
    default="anndata",
    reads={"source": ["fields", "lazy", "backed"]},  # lazy and backed are parsed as fields too
    outputs={"adata": (ad.AnnData, same_fields_as("source"))},
    check=_check_load,
)
def load(
    source: AnnDataPaths,
    *,
    fields: list[Field] = [ALL_FIELDS],  # noqa: B006
    lazy: list[Field] = [],  # noqa: B006
    backed: list[Field] = [],  # noqa: B006
    check_names: bool = True,
):
    """``fields`` of a base and its stores (``source``: ``[base, *stores]``) as one AnnData.

    Each field is read into memory, or ``lazy`` as a dask array, or ``backed``: left on disk as a zarr array or a
    sparse dataset. Lazy and backed fields are arrays of zarr stores (not of an ``.h5ad`` file). Checking a plan
    compares each store's shape with the base's, from metadata; with ``check_names`` the load also checks that each
    store was written for the base's obs and var names, which it reads anyway, so reordered cells are refused too.
    """


@implementation(load, name="anndata", accepts={}, produces=_read_forms)
def _load(source, *, fields, lazy, backed, check_names):
    stores = _Stores(source)
    if check_names:
        stores.check_names()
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
                        value = elem if isinstance(elem, zarr.Array) else ad.io.sparse_dataset(elem)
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
        raise ValueError(f"anndata:write writes a zarr store, not {Path(p['target']).suffix}: {p['target']}")


@step("anndata:write", default="anndata", reads={"adata": ["fields"]}, check=_check_write)
def write(adata: ad.AnnData, *, target: OutputPath, fields: list[Field] = [ALL_FIELDS]):  # noqa: B006
    """``fields`` of ``adata``, with its obs and var names, as a zarr store: a later load takes it after its base."""


@implementation(write, name="anndata", accepts={}, produces={})
def _write(adata, *, target, fields):
    with zarrs(), ad.settings.override(auto_shard_zarr_v3=True):
        adata.write_zarr(target.path)
    zarr.open_group(target.path, mode="r+").attrs[ATTR] = {"base": base_hash(adata.obs_names, adata.var_names)}
