"""Where AnnData enters and leaves a plan: ``anndata:load``, ``anndata:load_table`` and ``anndata:write``.

A load reads a base (zarr or ``.h5ad``) and the stores written for it as one AnnData, each with anndata-utils'
``read_anndata``. Each field is read into memory,
``lazy`` (a dask array) or ``backed`` (left on disk: a zarr array or a sparse dataset); the load refuses, before
anything runs, to read lazy or backed what is not an array in a zarr store. A write writes the fields it reads, with the obs and var names, to a new
zarr store: a later load takes it after its base.
"""

from __future__ import annotations

import functools
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple, cast

import anndata as ad
import pandas as pd
import zarr
from annchain import InputPaths, OutputPath, register_type, step
from annchain.fields import SameFieldsAs
from annchain.fields.utils import field_is_under, field_is_under_any, fields_under_none, format_field
from anndata.acc import AdRef, MapAcc, RefAcc
from anndata_utils import read_anndata

from annchain_anndata._fields import ARRAY_ENCODINGS, ARRAY_SLOTS, HANDLER, RAW_ERROR, SLOTS, accessor, path

H5 = (".h5ad", ".h5")


@contextmanager
def zarrs() -> Generator[None]:
    """Zarrs' codec pipeline, for the arrays opened inside the block (lazy arrays, opened when computed, use zarr's)."""
    with zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"}):
        yield


@contextmanager
def _open(path: Path) -> Generator[Any]:
    """The root group of a store: zarr, or an h5py file for ``.h5ad``."""
    if path.suffix not in H5:
        yield zarr.open_group(path, mode="r")
        return
    import h5py

    with h5py.File(path, "r") as g:
        yield g


def _elements(g: Any) -> dict[tuple, Any]:
    out: dict[tuple, Any] = {("layers", None): g["X"]} if "X" in g else {}
    for df in ("obs", "var"):
        out |= {(df, c): g[df][c] for c in (g[df].attrs.get("column-order", []) if df in g else [])}
    for slot in SLOTS[2:]:
        out |= {(slot, k): g[slot][k] for k in (g[slot].keys() if slot in g else [])}
    return out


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
                    raise ValueError(f"{format_field(f)} is in both {self.where[f].path} and {s}")
                self.where[f] = Stored(s, e.attrs.get("encoding-type"))

    def selected(self, fields: Iterable[tuple] | None) -> dict[tuple, Stored]:
        """The fields under ``fields`` (``None``: every field), with their store and encoding."""
        if fields is None:
            if self.has_raw:
                raise ValueError(RAW_ERROR)
            return dict(self.where)
        fields = tuple(fields)
        return {f: w for f, w in self.where.items() if field_is_under_any(f, fields)}


def _mode(f: tuple, lazy: Iterable[tuple], backed: Iterable[tuple]) -> str | None:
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

    field_types = HANDLER.field_types
    parse = HANDLER.parse
    path = HANDLER.path

    def fields(self, paths: AnnDataPaths) -> dict[tuple, Stored]:
        return paths.listed.where

    def select(self, paths: AnnDataPaths, fields: Iterable[tuple] | None) -> AnnDataPaths:
        paths.listed.selected(fields)
        return paths


register_type(AnnDataPaths, name="anndata:paths", handler=AnnDataPathsFieldHandler())


def _check_load(
    fields: list[AdRef | RefAcc | MapAcc] | None,
    lazy: list[AdRef | RefAcc | MapAcc],
    backed: list[AdRef | RefAcc | MapAcc],
) -> None:
    loaded = None if fields is None else list(map(path, fields))
    lazy_paths, backed_paths = list(map(path, lazy)), list(map(path, backed))
    for name, given in (("lazy", lazy_paths), ("backed", backed_paths)):
        if loaded is not None and len(extra := [format_field(f) for f in fields_under_none(given, loaded)]) > 0:
            raise ValueError(f"{name} names {extra}, which are not among the fields loaded")
        if len(frames := [format_field(f) for f in given if f[0] not in ARRAY_SLOTS]) > 0:
            raise ValueError(
                f"{name} names {frames}; only arrays (X, layers, obsm, varm, obsp, varp) can be read {name}"
            )
    overlap = [f for f in lazy_paths if any(field_is_under(f, b) or field_is_under(b, f) for b in backed_paths)]
    if len(overlap) > 0:
        raise ValueError(f"{[format_field(f) for f in overlap]} are both lazy and backed")


@step(
    "anndata:load",
    reads={"source": ["fields"]},
    outputs={"adata": (ad.AnnData, SameFieldsAs("source"))},
    validate_params=_check_load,
)
def load(
    source: AnnDataPaths,
    *,
    fields: list[AdRef | RefAcc | MapAcc] | None = None,
    lazy: list[AdRef | RefAcc | MapAcc] = [],  # noqa: B006
    backed: list[AdRef | RefAcc | MapAcc] = [],  # noqa: B006
):
    """``fields`` (``None``: every field) of a base and its stores (``source``: ``[base, *stores]``) as one AnnData.

    Each field is read into memory, or ``lazy`` as a dask array, or ``backed``: left on disk as a zarr array or a
    sparse dataset. Lazy and backed fields are arrays of zarr stores (not of an ``.h5ad`` file). Checking a plan
    compares each store's shape with the base's, from metadata; the names are not compared.
    """
    stores = source.listed
    lazy_paths, backed_paths = list(map(path, lazy)), list(map(path, backed))
    mode_of = lambda f: _mode(f, lazy_paths, backed_paths)
    by_path: dict[Path, list[tuple]] = {}
    selected = stores.selected(None if fields is None else map(path, fields))
    for f, (where, encoding) in selected.items():  # refused before anything is read
        mode = mode_of(f)
        if mode is not None and (where.suffix in H5 or encoding not in ARRAY_ENCODINGS):
            store = "an h5ad file" if where.suffix in H5 else "a zarr store"
            raise ValueError(
                f"{format_field(f)} is encoded as {encoding} in {store}; only arrays in zarr stores can be read {mode}"
            )
        by_path.setdefault(where, []).append(f)
    parts = {}
    with zarrs():  # read_anndata opens its arrays, backed ones included, under the settings around it
        for where, fs in {stores.base: [], **by_path}.items():  # the base, whose obs and var names the AnnData takes
            refs = cast("dict[tuple, AdRef | RefAcc]", {f: accessor(f) for f in fs})  # stored: [slot, key], no slot
            parts[where] = read_anndata(
                where,
                fields=list(refs.values()),
                backed_fields=[r for f, r in refs.items() if mode_of(f) == "backed"],
                lazy_fields=[r for f, r in refs.items() if mode_of(f) == "lazy"],
                ignore_obs_names=where != stores.base,  # a store's are its base's
            )
    base = parts.pop(stores.base)
    obs, var = (  # columns at once: one by one fragments a wide frame
        getattr(base, df).assign(**{c: s.array for part in parts.values() for c, s in getattr(part, df).items()})
        for df in ("obs", "var")
    )
    adata = ad.AnnData(obs=obs, var=var)  # before the fields: setting obs re-indexes obsm dataframes
    for part in (base, *parts.values()):
        for f, value in HANDLER.fields(part).items():
            if f[0] in ("obs", "var"):
                continue
            if part is not base and f[0] == "obsm" and isinstance(value, pd.DataFrame):  # numbered obs names
                value.index = adata.obs_names.rename(value.index.name)  # with its own index name, as anndata reads it
            HANDLER.put(adata, f, value)
    return adata


SEPARATORS = {".csv": ",", ".tsv": "\t"}


def _check_load_table(columns: list[str] | None) -> None:
    if isinstance(columns, str):
        raise TypeError(f"columns is a list of column names, e.g. [{columns!r}]")


@step("anndata:load_table", outputs={"table": (ad.AnnData, [["obsm", "{key}"]])}, validate_params=_check_load_table)
def load_table(source: InputPaths, *, index: str, columns: list[str] | None = None, key: str = "values"):
    """A table of entities as an AnnData: one obs per row, named by its ``index`` column, ``columns`` as ``obsm[key]``.

    ``source`` is one ``.csv`` or ``.tsv`` file, read with pandas' ``read_csv`` (comma or tab separated, by the
    suffix). The names are read as text, and only an empty cell is missing, so an entity may be called ``NA``. Each
    row has a name, and each name is one row's. The AnnData has no var.

    Parameters
    ----------
    index
        The column naming each row: its obs name.
    columns
        The columns of values, together ``obsm[key]``; numbers, not booleans. Without it, all but ``index``.
    key
        The ``obsm`` key of the values.

    Notes
    -----
    Reads the whole file into memory. ``columns`` become one dense numpy array in memory, of the dtype they share
    (integer and float columns together give float64).

    Examples
    --------
    - {step: "anndata:load_table", inputs: {source: drugs}, index: drug, key: embedding}
    - {step: "anndata:load_table", inputs: {source: drugs}, index: drug, columns: [e0, e1, e2], key: embedding}
    """
    path = source.path
    if path.suffix not in SEPARATORS:
        raise ValueError(f"{path} is not one of {', '.join(SEPARATORS)}")
    frame = pd.read_csv(path, sep=SEPARATORS[path.suffix], dtype={index: str}, keep_default_na=False, na_values=[""])
    if len(frame) == 0:
        raise ValueError(f"{path} has no rows")
    if index not in frame:
        raise KeyError(f"{path} has no column {index!r} to name its rows; it has {list(frame.columns)[:10]}")
    names = frame.pop(index)
    if names.isna().any():
        raise ValueError(f"{path}: {int(names.isna().sum())} rows have no {index!r}")
    if names.duplicated().any():
        raise ValueError(
            f"{path}: {index!r} names each row once; {names[names.duplicated()].tolist()[:5]} are repeated"
        )
    if columns is not None and len(missing := [c for c in columns if c not in frame]) > 0:
        raise KeyError(f"{path} has no columns {missing[:10]}")
    values = frame if columns is None else frame[columns]
    numeric = pd.api.types.is_numeric_dtype
    if len(other := [c for c, d in values.dtypes.items() if not numeric(d) or pd.api.types.is_bool_dtype(d)]) > 0:
        raise TypeError(f"{path}: columns {other[:10]} are not numbers; name the numeric ones in columns")
    return ad.AnnData(obs=pd.DataFrame(index=names.to_numpy()), obsm={key: values.to_numpy()})


def _check_write(target: Path) -> None:
    if target.suffix in H5:
        raise ValueError(f"the target is a zarr store, not {target.suffix}: {target}")


@step("anndata:write", reads={"adata": ["fields"]}, validate_params=_check_write)
def write(adata: ad.AnnData, *, target: OutputPath, fields: list[AdRef | RefAcc | MapAcc] | None = None):
    """``fields`` (``None``: every field) of ``adata``, with its obs and var names, as a zarr store: a later load takes it after its base."""
    target.path.mkdir()  # fails if the path exists: a target is never replaced
    with zarrs(), ad.settings.override(auto_shard_zarr_v3=True):
        adata.write_zarr(target.path, convert_strings_to_categoricals=False)  # converting changes adata in place
