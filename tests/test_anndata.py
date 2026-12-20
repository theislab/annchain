import collections
import itertools
import subprocess
import sys
from typing import Any

import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr
from annchain_core import Chain, InputPaths, OutputPath, Plan, PlanError, step
from anndata.acc import AdRef
from plans import run_step
from zarrs import ZarrsCodecPipeline

from annchain import HANDLER, concat, select, select_fields, sort
from annchain import load as load_step
from annchain import write as write_step


def load(source="cells", **params):
    return {"step": "anndata:load", "inputs": {"source": source}, **params}


def write(target, fields, obj="adata"):
    return {
        "step": "anndata:write",
        "inputs": {"adata": obj},
        "target": str(target),
        "fields": fields,
    }


@step("tests:picked", reads={"adata": [["obs", "drug"]]}, writes={"adata": ["out"]})
def picked(adata: ad.AnnData, *, out: AdRef):
    """Whether each cell's drug is d0, as ``out``."""
    return {"out": (adata.obs["drug"] == "d0").to_numpy()}


def mask(out="picked", obj="adata"):
    return {"step": "tests:picked", "inputs": {"adata": obj}, "out": ["obs", out]}


READERS = itertools.count()


def reader():
    """A step reading X, recording what it got."""
    seen = []

    @step(f"tests:reads_x_{next(READERS)}", reads={"adata": [("layers", None)]})
    def reads_x(adata: ad.AnnData):
        seen.append(adata.X)

    return {"step": reads_x, "inputs": {"adata": "adata"}}, seen


def test_discovery_only_needs_names(adata, base, monkeypatch):
    def unexpected(self, key):
        pytest.fail(f"discovery fetched {key!r}")

    monkeypatch.setattr(pd.DataFrame, "__getitem__", unexpected)
    monkeypatch.setattr(type(adata.layers), "__getitem__", unexpected)
    paths = load_step.inputs["source"](base)
    on_disk = load_step.field_handlers["fields"]
    expected = {("layers", None), ("obs", "drug"), ("var", "shared")}
    assert set(HANDLER.fields(adata)) == set(on_disk.fields(paths)) == expected


def test_selecting_obs_does_not_slice_layers_on_a_view(adata, monkeypatch):
    adata.layers["counts"] = adata.X
    view = adata[[1, 4, 8]]

    def unexpected(self, key):
        pytest.fail(f"selection fetched layer {key!r}")

    monkeypatch.setattr(type(view.layers), "__getitem__", unexpected)
    selected = HANDLER.select(view, [("obs", "drug")])
    assert list(selected.obs_names) == list(view.obs_names)
    assert set(HANDLER.fields(selected)) == {("obs", "drug")}


def test_load_reads_only_the_fields_asked_for(base, adata):
    loaded = Plan(
        {"cells": InputPaths(base)}, [load(fields=[("layers", None), ["obs", "drug"]])], returns={"adata": None}
    ).run()["adata"]
    assert list(loaded.obs) == ["drug"] and loaded.obs_names.equals(adata.obs_names)
    np.testing.assert_array_equal(loaded.X.toarray(), adata.X.toarray())


def test_a_wide_obs_loads_without_fragmenting(adata, tmp_path):
    wide = pd.DataFrame({f"c{i}": np.full(adata.n_obs, i) for i in range(120)}, index=adata.obs_names)
    adata.obs = pd.concat([adata.obs, wide], axis=1)
    adata.write_zarr(path := tmp_path / "wide.zarr")
    assert list(
        Plan({"cells": InputPaths(path)}, [load(fields=[["obs"]])], returns={"adata": None}).run()["adata"].obs
    ) == list(adata.obs)


@pytest.mark.parametrize(
    ("mode", "cls"),
    [
        ({}, sp.csr_matrix),
        ({"lazy": [("layers", None)]}, da.Array),
        ({"backed": [("layers", None)]}, ad.abc.CSRDataset),
        ({"backed": [("layers", None)], "dense": True}, zarr.Array),
    ],
)
def test_each_field_is_read_eagerly_lazily_or_backed(base, mode, cls):
    if mode.pop("dense", False):
        a = ad.read_zarr(base)
        a.X = a.X.toarray()
        a.write_zarr(base := base.parent / "dense.zarr")
    read, seen = reader()
    Plan({"cells": InputPaths(base)}, [load(fields=[("layers", None)], **mode), read]).run()
    assert isinstance(seen[0], cls)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"fields": [["obs", "drug"]], "lazy": [["obs", "drug"]]},
            r"only arrays \(X, layers, obsm, varm, obsp, varp\) can be read lazy",
        ),
        (
            {"fields": [("layers", None)], "lazy": [["obsm"]]},
            "lazy names .* not among the fields loaded",
        ),
        (
            {"fields": [("layers", None)], "lazy": [("layers", None)], "backed": [("layers", None)]},
            "both lazy and backed",
        ),
        ({"lazy": [[]]}, r"not an AnnData field: \[\]"),
        ({"lazy": None}, r"lazy is a list of fields, got None"),
        ({"fields": [["obsm", "pca"]]}, r"reads \['\[obsm, pca\]'\] of 'cells', which no input"),
        ({"fields": ["X"]}, "fields are JSON lists"),
    ],
)
def test_impossible_loads_are_refused(base, params, message):
    with pytest.raises(PlanError, match=message):
        Plan({"cells": InputPaths(base)}, [load(**params)]).check()


def test_an_h5ad_is_read_into_memory_only(adata, tmp_path):
    adata.write_h5ad(path := tmp_path / "cells.h5ad")
    assert (
        Plan({"cells": InputPaths(path)}, [load(fields=[("layers", None)])], returns={"adata": None})
        .run()["adata"]
        .shape
        == adata.shape
    )
    with pytest.raises(
        ValueError,
        match=r"\[layers, null\] is encoded as csr_matrix in an h5ad file; only arrays in zarr stores can be read backed",
    ):
        Plan({"cells": InputPaths(path)}, [load(fields=[("layers", None)], backed=[("layers", None)])]).run()


@pytest.fixture
def store(base, tmp_path):
    """A store of the obs column ``picked``, beside ``base``."""
    steps = [load(fields=[["obs", "drug"]]), mask(), write(out := tmp_path / "picked.zarr", [["obs", "picked"]])]
    Plan({"cells": InputPaths(base)}, steps).run()
    return out


def test_a_written_store_is_read_after_its_base(base, store):
    assert set(ad.read_zarr(store).obs) == {"picked"}
    loaded = Plan(
        {"cells": InputPaths([base, store])},
        [load(fields=[["obs", "picked"], ("layers", None)])],
        returns={"adata": None},
    ).run()["adata"]
    assert loaded.obs["picked"].sum() == 20
    with pytest.raises(PlanError, match="is in both"):
        Plan({"cells": InputPaths([base, store, store])}, [load()]).check()


def test_a_store_gives_its_dataframes_columns_and_uns_to_the_base(base, adata, tmp_path):
    store = ad.AnnData(obs=pd.DataFrame(index=adata.obs_names), var=pd.DataFrame(index=adata.var_names))
    store.obsm["meta"] = pd.DataFrame({"x": np.arange(adata.n_obs)}, index=adata.obs_names)
    store.var["flag"] = np.arange(adata.n_vars) % 2 == 0
    store.uns["table"] = pd.DataFrame({"y": [1, 2, 3]}, index=["a", "b", "c"])
    store.write_zarr(path := tmp_path / "store.zarr")
    fields = [["obsm", "meta"], ["var", "flag"], ["uns", "table"], ["obs", "drug"]]
    loaded = Plan({"cells": InputPaths([base, path])}, [load(fields=fields)], returns={"adata": None}).run()["adata"]
    pd.testing.assert_index_equal(loaded.obs_names, adata.obs_names)
    pd.testing.assert_frame_equal(loaded.obsm["meta"], store.obsm["meta"])
    pd.testing.assert_series_equal(loaded.var["flag"], store.var["flag"])
    pd.testing.assert_frame_equal(loaded.uns["table"], store.uns["table"])  # not aligned to an axis: as written
    pd.testing.assert_series_equal(loaded.obs["drug"], ad.read_zarr(base).obs["drug"])  # as anndata reads it


def test_a_load_lists_a_store_once_to_check_and_once_to_run(base, store, monkeypatch):
    opened, open_group = [], zarr.open_group
    monkeypatch.setattr(zarr, "open_group", lambda path, **kw: opened.append(path) or open_group(path, **kw))
    Plan({"cells": InputPaths([base, store])}, [load(fields=[["obs", "picked"]])]).run()
    assert opened.count(store) == 3  # listed when checked and when run, then read


def test_a_store_combines_only_with_its_base(store, tmp_path, make):
    other = make()[:10].copy()
    other.write_zarr(other_base := tmp_path / "other.zarr")
    with pytest.raises(PlanError, match=r"picked.zarr has 220 obs and 6 var; its base .*other.zarr has 10 and 6"):
        Plan({"cells": InputPaths([other_base, store])}, [load()]).check()


def test_stores_are_checked_by_shape_only(store, tmp_path, make):
    make()[::-1].copy().write_zarr(reversed_base := tmp_path / "reversed.zarr")
    both = {"cells": InputPaths([reversed_base, store])}
    assert (
        Plan(both, [load(fields=[["obs", "picked"]])], returns={"adata": None}).run()["adata"].n_obs == 220
    )  # same shape: not refused
    with pytest.raises(PlanError, match=r"takes no parameter \['check_names'\]"):
        Plan(both, [load(fields=[["obs", "picked"]], check_names=True)]).check()


def test_a_chain_reads_what_an_earlier_plan_writes(base, tmp_path):
    store = tmp_path / "picked.zarr"
    chain = Chain(
        {
            "pick": {
                "inputs": {"cells": str(base)},
                "steps": [
                    load(fields=[["obs", "drug"]]),
                    mask(),
                    write(store, [["obs", "picked"]]),
                ],
            },
            "use": {
                "inputs": {"cells": [str(base), str(store)]},
                "steps": [
                    load(fields=[["obs", "picked"]]),
                    mask("again"),
                    write(tmp_path / "x.zarr", [["obs", "again"]]),
                ],
            },
        }
    )
    with pytest.raises(PlanError, match=r"plan 'use': step 2 .*reads \['\[obs, drug\]'\]"):
        chain.check()
    chain.plans["use"].steps[0].params["fields"] = [["obs", "picked"], ["obs", "drug"]]
    assert chain.run() == ["pick", "use"]


def test_a_whole_read_with_raw_fails_at_selection(adata):
    adata.raw = adata
    plan = Plan({"a": adata}, [{"step": select_fields, "inputs": {"adata": "a"}}])
    plan.check()
    with pytest.raises(ValueError, match="AnnData.raw"):
        plan.run()


def test_a_whole_load_with_raw_fails_during_planning(adata, tmp_path):
    adata.raw = adata
    adata.write_zarr(path := tmp_path / "raw.zarr")
    with pytest.raises(PlanError, match="AnnData.raw"):
        Plan({"cells": InputPaths(path)}, [load()]).check()


def test_a_whole_return_preserves_raw_without_a_whole_read(adata):
    adata.raw = adata
    result = Plan({"adata": adata}, [mask()], returns={"adata": None}).run()["adata"]
    assert "picked" in result.obs and "picked" not in adata.obs
    np.testing.assert_array_equal(result.raw.X.toarray(), adata.raw.X.toarray())
    assert result.raw.var_names.equals(adata.raw.var_names)


def test_a_lazy_field_is_written_as_it_is_computed(base, adata, tmp_path):
    Plan(
        {"cells": InputPaths(base)},
        [
            load(fields=[("layers", None)], lazy=[("layers", None)]),
            write(out := tmp_path / "out.zarr", [("layers", None)]),
        ],
    ).run()
    np.testing.assert_array_equal(ad.read_zarr(out).X.toarray(), adata.X.toarray())


@pytest.mark.parametrize(
    ("name", "write", "read"), [("cells.zarr", "write_zarr", ad.read_zarr), ("cells.h5ad", "write_h5ad", ad.read_h5ad)]
)
def test_a_load_names_the_index_as_anndata_does(adata, tmp_path, name, write, read):
    adata.obs.index.name = "cell"
    getattr(adata, write)(path := tmp_path / name)
    loaded, expected = run_step(load_step, InputPaths(path), fields=[("layers", None)])["adata"], read(path)
    assert [loaded.obs.index.name, loaded.var.index.name] == [expected.obs.index.name, expected.var.index.name]


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, None),
        ({"keep": [("layers", None), ["obsm"]], "drop": [["obsm", "umap"]]}, {("layers", None), ("obsm", "pca")}),
        ({"drop": [["layers"], ["obs", "drug"], ["uns"], ["obsm", "umap"]]}, {("var", "shared"), ("obsm", "pca")}),
    ],
    ids=["all", "keep-prefix", "drop-prefix"],
)
def test_select_fields_reuses_the_private_selection(adata, params, expected, monkeypatch):
    adata.obsm["pca"] = np.zeros((adata.n_obs, 2))
    adata.obsm["umap"] = np.zeros((adata.n_obs, 2))
    adata.layers["counts"] = adata.X
    adata.uns["fit"] = {"x": 1}
    original = set(HANDLER.fields(adata))
    select_input = HANDLER.select
    seen = []

    def record(value, fields):
        seen.append(select_input(value, fields))
        return seen[-1]

    monkeypatch.setattr(HANDLER, "select", record)
    out = run_step(select_fields, adata, **params)["selected"]
    assert out is seen[0] and out is not adata
    assert set(HANDLER.fields(out)) == (original if expected is None else expected)
    assert out.obs_names.equals(adata.obs_names)
    assert np.shares_memory(out.obsm["pca"], adata.obsm["pca"])
    assert set(HANDLER.fields(adata)) == original


def test_select_fields_keeps_only_the_fields_kept(base):
    pick = {"step": "anndata:select_fields", "inputs": {"adata": "adata"}, "drop": [("layers", None)]}
    out = Plan({"cells": InputPaths(base)}, [load(), pick], returns={"selected": None}).run()["selected"]
    assert set(HANDLER.fields(out)) == {("obs", "drug"), ("var", "shared")}


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"keep": [["obs"]], "drop": [("layers", None)]}, r"drop names \['\[layers, null\]'\], which keep does not"),
        ({"drop": None}, r"drop is a list of fields, got None"),
    ],
)
def test_select_fields_refuses_to_drop_what_it_does_not_keep(base, params, message):
    pick = {"step": "anndata:select_fields", "inputs": {"adata": "adata"}, **params}
    with pytest.raises(PlanError, match=message):
        Plan({"cells": InputPaths(base)}, [load(), pick]).check()


def test_select_renames_then_reorders_by_the_new_names(adata):
    out = run_step(select, adata, axis="var", names=["m3", "CD41", "m1"], rename={"m0": "CD41", "m2": "x"})["selected"]
    assert list(out.var_names) == ["m3", "CD41", "m1"]
    assert adata.n_vars == 6  # the input is untouched
    np.testing.assert_array_equal(out.X.toarray()[:, 1], adata.X.toarray()[:, 0])
    assert list(run_step(select, adata, axis="var", mask=["var", "shared"])["selected"].var_names) == [
        "m0",
        "m1",
        "m3",
        "m5",
    ]
    assert list(run_step(select, adata, axis="var", rename={"m0": "CD41"})["selected"].var_names) == [
        "CD41",
        *adata.var_names[1:],
    ]


@pytest.mark.filterwarnings("ignore:Variable names are not unique")
def test_rename_keeps_names_that_already_repeat_and_refuses_new_repeats(adata):
    adata.var_names = ["m0", "m0", *adata.var_names[2:]]
    assert list(run_step(select, adata, axis="var", rename={"m2": "CD41"})["selected"].var_names[:3]) == [
        "m0",
        "m0",
        "CD41",
    ]
    with pytest.raises(ValueError, match=r"rename makes var names repeat: \['m0'\]"):
        run_step(select, adata, axis="var", rename={"m2": "m0"})


@pytest.mark.filterwarnings("ignore:Observation names are not unique")
def test_a_mask_selects_by_position_when_names_repeat(adata):
    adata.obs_names = ["c"] * adata.n_obs
    adata.obs["first"] = np.arange(adata.n_obs) < 3
    assert run_step(select, adata, mask=["obs", "first"])["selected"].n_obs == 3


@pytest.mark.parametrize("as_view", [False, True], ids=["whole", "view"])
@pytest.mark.parametrize(
    ("slot", "key", "buffer"),
    [
        ("layers", None, lambda a: a.X.data),
        ("obsm", "x", lambda a: a.obsm["x"]),
        ("uns", "fit", lambda a: a.uns["fit"]["mean"]),
    ],
)
def test_borrowed_buffers_are_read_only(adata, slot, key, buffer, as_view):
    @step(f"tests:zero_{slot}_{as_view}", reads={"adata": [(slot, key)]})
    def zero(adata: ad.AnnData):
        buffer(adata)[:] = 0

    adata.obsm["x"] = np.ones((adata.n_obs, 2))
    adata.uns["fit"] = {"mean": np.ones(3), "note": ["a"]}
    before = buffer(adata).copy()
    source = adata[:5] if as_view else adata
    with pytest.raises(ValueError, match="read-only"):
        run_step(zero, source)
    np.testing.assert_array_equal(buffer(adata), before)
    assert source.is_view == as_view


def test_editing_obs_with_loc_stays_local(adata):
    @step("tests:shift_in_place", reads={"adata": [("obs", "dose")]})
    def shift_in_place(adata: ad.AnnData):
        obs: Any = adata.obs
        obs.loc[adata.obs_names[0], "dose"] = -1.0

    adata.obs["dose"] = np.arange(adata.n_obs, dtype=float)
    run_step(shift_in_place, adata)
    assert adata.obs["dose"].iloc[0] == 0.0


def test_only_returned_fields_survive_edits_to_a_private_container(adata):
    @step("tests:edit_selection", reads_all=("adata",), writes={"adata": [["layers", "scaled"]]})
    def edit(adata: ad.AnnData):
        assert isinstance(adata.X, sp.csr_matrix) and isinstance(adata.obs, pd.DataFrame)
        adata.X = adata.X * 2
        del adata.obs["drug"]
        adata.var["tmp"] = True
        adata.uns["scratch"] = 1
        del adata.layers["original"]
        return {("layers", "scaled"): adata.X}

    adata.layers["original"] = adata.X
    before = adata.X.copy()
    steps = [{"step": edit, "inputs": {"adata": "a"}}, mask(obj="a")]
    result = Plan({"a": adata}, steps, returns={"a": None}).run()["a"]
    for value in (adata, result):
        assert (value.X != before).nnz == 0
        assert "original" in value.layers and "drug" in value.obs
        assert "tmp" not in value.var and "scratch" not in value.uns
    assert "scaled" not in adata.layers and "picked" not in adata.obs
    assert (result.layers["scaled"] != before * 2).nnz == 0
    assert "picked" in result.obs


@pytest.mark.parametrize("fields", [None, [("obs", "dose")]])
def test_private_obs_can_share_column_storage(adata, fields):
    adata.obs["dose"] = np.arange(adata.n_obs, dtype=float)
    given = HANDLER.select(adata, fields)
    if not pd.__version__.startswith("2."):
        assert np.shares_memory(given.obs["dose"].to_numpy(), adata.obs["dose"].to_numpy())
    given.obs.index.name = "cell"
    given.obs.columns.name = "field"
    given.obs["dose"] = -1.0
    assert adata.obs.index.name is None and adata.obs.columns.name is None
    assert adata.obs["dose"].iloc[0] == 0.0


def test_uns_copies_frames_and_shares_numeric_arrays(adata):
    frames = [pd.DataFrame({"x": np.arange(3.0)}), pd.DataFrame({"y": np.arange(3.0)})]
    adata.uns["frames"], adata.uns["fit"] = frames, {"mean": np.ones(3)}
    given = HANDLER.select(adata, [("uns", "frames"), ("uns", "fit")])
    assert given.uns["frames"] is not frames  # the step's own list
    assert not np.shares_memory(given.uns["frames"][0]["x"].to_numpy(), frames[0]["x"].to_numpy())
    assert np.shares_memory(given.uns["fit"]["mean"], adata.uns["fit"]["mean"])


@pytest.mark.parametrize(
    ("kind", "column", "write"),
    [
        pytest.param("float", np.arange(6, dtype=float), lambda c: c.array.__setitem__(0, -1.0), id="float via .array"),
        pytest.param(
            "int64", pd.array(range(6), dtype="Int64"), lambda c: c.array.__setitem__(0, -1), id="Int64 via .array"
        ),
        pytest.param(
            "cat", pd.Categorical(list("abcabc")), lambda c: c.values.__setitem__(0, "b"), id="categorical via .values"
        ),
    ],
)
def test_a_step_can_edit_a_private_copy_of_a_column(adata, kind, column, write):
    @step(f"tests:write_through_{kind}", reads={"adata": [("obs", "col")]}, writes={"adata": [["obs", "edited"]]})
    def write_through(adata: ad.AnnData):
        edited = adata.obs["col"].copy()
        write(edited)
        return {("obs", "edited"): edited}

    adata = adata[:6].copy()
    adata.obs["col"] = column
    before = adata.obs["col"].copy()
    result = run_step(write_through, adata)["adata"]
    assert result.obs["edited"].iloc[0] != before.iloc[0]
    pd.testing.assert_series_equal(result.obs["col"], before)
    pd.testing.assert_series_equal(adata.obs["col"], before)


def test_a_change_to_an_obsm_frame_stays_local(adata):
    @step("tests:frame_in_place", reads={"adata": [("obsm", "df")]})
    def frame_in_place(adata: ad.AnnData):
        df: Any = adata.obsm["df"]
        df.iloc[0, 0] = -1.0

    adata.obsm["df"] = pd.DataFrame({"x": np.arange(adata.n_obs, dtype=float)}, index=adata.obs_names)
    run_step(frame_in_place, adata)
    assert adata.obsm["df"].iloc[0, 0] == 0.0


def test_what_is_nested_in_uns_is_shared_read_only_or_copied(adata):
    seen, pair = {1}, (np.ones(2), [np.ones(2)])
    adata.uns["fit"] = {
        "seen": seen,
        "pair": pair,
        "cat": pd.Categorical(["a"], categories=["a", "b"]),
        "dd": collections.defaultdict(int),
    }
    given = HANDLER.select(adata, [("uns", "fit")]).uns["fit"]
    given["seen"].add(2)
    given["cat"][0] = "b"
    assert adata.uns["fit"]["cat"][0] == "a"
    given["dd"]["new"] += 1  # still a defaultdict
    for a in (given["pair"][0], given["pair"][1][0]):
        with pytest.raises(ValueError, match="read-only"):
            a[0] = 0
    assert seen == {1} and (pair[0] == 1).all() and (pair[1][0] == 1).all() and "new" not in adata.uns["fit"]["dd"]


def test_uns_preserves_array_semantics_and_isolates_mutable_metadata(adata):
    records = np.rec.array([(1,)], dtype=[("score", int)])
    adata.uns["fit"] = {"records": records, "row": records[0], "masked": np.ma.array([1, 9], mask=[False, True])}
    adata.uns["labels"] = {"a"}
    selected = HANDLER.select(adata, [("uns",)])
    fit = selected.uns["fit"]
    assert fit["masked"].mean() == 1
    assert fit["records"].score[0] == 1
    fit["row"]["score"] = 2
    selected.uns["labels"].add("b")
    assert records.score[0] == 1 and adata.uns["labels"] == {"a"}


@pytest.mark.parametrize("slot", ["obsm", "uns"])
def test_frame_index_names_are_local(adata, slot):
    frames = getattr(adata, slot)
    frames["frame"] = adata.obs.copy()
    given = HANDLER.select(adata, [(slot, "frame")])
    getattr(given, slot)["frame"].index.name = "new"
    assert frames["frame"].index.name is None


def test_returned_columns_can_be_edited_independently(adata):
    @step("tests:copy_dose", reads={"adata": [["obs", "dose"]]}, writes={"adata": [["obs", "d2"]]})
    def copy_dose(adata: ad.AnnData):
        return {("obs", "d2"): adata.obs["dose"]}

    adata.obs["dose"] = 1
    steps = [{"step": copy_dose, "inputs": {"adata": "a"}}]
    result = Plan({"a": adata}, steps, returns={"a": [["obs", "d2"]]}).run()["a"]
    adata.obs.loc["c0", "dose"] = 2
    assert result.obs.loc["c0", "d2"] == 1
    result.obs.loc["c0", "d2"] = 3
    assert adata.obs.loc["c0", "dose"] == 2


def test_selected_sparse_view_cannot_write_back_to_parent(adata):
    view = adata[:5]
    given = HANDLER.select(view, [("layers", None)])
    with pytest.raises(ValueError, match="read-only"):
        given.X[0, 0] = -1
    assert adata.X[0, 0] != -1 and view.is_view


def test_a_dict_in_uns_that_holds_itself_is_copied(adata):
    loop: dict = {"x": np.ones(2)}
    loop["self"] = loop
    adata.uns["loop"] = loop
    given = HANDLER.select(adata, [("uns", "loop")]).uns["loop"]
    assert given["self"] is given and given is not loop


@pytest.fixture
def parts(adata):
    return {"a": adata[:30].copy(), "b": adata[30:50].copy()}


def test_concat_keeps_selected_fields_and_label(parts):
    for part in parts.values():
        part.obs["extra"] = 1
        part.obsm["df"] = pd.DataFrame({"x": range(part.n_obs)}, index=part.obs_names)
    joined = run_step(concat, parts, fields=[("obs", "drug"), ("obsm", "df")], label="donor")["adata"]
    assert joined.obs["donor"].value_counts().to_dict() == {"a": 30, "b": 20}
    assert set(joined.obs) == {"drug", "donor"}
    assert joined.X is None
    assert joined.obsm["df"].shape == (50, 1)


def test_concat_checks_member_fields_and_downstream_steps(parts):
    spec = {
        "step": concat,
        "inputs": {"parts": {"plate1": "a", "plate2": "b"}},
        "fields": [["obs", "drug"]],
        "label": "donor",
    }
    Plan(parts, [spec, mask()]).check()
    with pytest.raises(PlanError, match="would overwrite.*donor"):
        Plan(parts, [spec, mask("donor")]).check()
    with pytest.raises(PlanError, match="reads.*layers"):
        Plan(parts, [spec, reader()[0]]).check()
    del parts["b"].obs["drug"]
    with pytest.raises(PlanError, match="reads.*drug.*'b'"):
        Plan(parts, [spec]).check()


def test_concat_requires_aligned_variables(parts):
    parts["b"] = parts["b"][:, ::-1].copy()
    with pytest.raises(ValueError, match="same var names in the same order"):
        run_step(concat, parts, fields=[("layers", None)])


@pytest.mark.parametrize(
    ("left", "right"),
    [(2, 3), ("x", "y"), ("x", 1), (1, "x")],
    ids=["width", "columns", "frame-array", "array-frame"],
)
def test_concat_refuses_incompatible_obsm(parts, left, right):
    for part, columns in ((parts["a"], left), (parts["b"], right)):
        part.obsm["coords"] = (
            np.ones((part.n_obs, columns))
            if isinstance(columns, int)
            else pd.DataFrame({columns: 1}, index=part.obs_names)
        )
    with pytest.raises(ValueError, match="incompatible.*coords"):
        run_step(concat, parts, fields=[("obsm", "coords")])


def test_select_refuses_a_collection(parts):
    with pytest.raises(PlanError, match="'adata' is of type dict; the step takes anndata:anndata"):
        run_step(select, parts, names=["c0"])


def test_sort_is_stable():
    adata = ad.AnnData(obs={"g": [2, 1, 2, 1]}, var={"v": [0]}, X=np.arange(4.0)[:, None])
    adata.obs_names = ["a", "b", "c", "d"]
    assert list(run_step(sort, adata, by=[["obs", "g"]])["sorted"].obs_names) == ["b", "d", "a", "c"]


def test_concat_keeps_selected_shared_annotations(parts):
    for part in parts.values():
        part.varm["loadings"] = np.arange(12.0).reshape(6, 2)
        part.uns["kept"] = part.uns["dropped"] = "same"
    fields = [("var", "shared"), ("varm", "loadings"), ("uns", "kept")]
    joined = run_step(concat, parts, fields=fields)["adata"]
    assert joined.var["shared"].equals(parts["a"].var["shared"])
    np.testing.assert_array_equal(joined.varm["loadings"], parts["a"].varm["loadings"])
    assert dict(joined.uns) == {"kept": "same"}
    parts["b"].var["shared"] = False
    with pytest.raises(ValueError, match="lacks.*shared"):
        run_step(concat, parts, fields=fields)


@pytest.mark.parametrize("name", ["out.h5ad", "out.h5"])
def test_a_write_to_an_h5ad_target_is_refused(base, tmp_path, name):
    with pytest.raises(PlanError, match="is a zarr store, not"):
        Plan(
            {"cells": InputPaths(base)}, [load(fields=[("layers", None)]), write(tmp_path / name, [("layers", None)])]
        ).check()


def test_concat_refuses_repeated_obs_names_unless_made_unique(make):
    parts = {"a": make()[:30].copy(), "b": make()[:30].copy()}
    with pytest.raises(ValueError, match=r"obs names repeat across parts, e.g. \['c0'.*index_unique"):
        run_step(concat, parts, fields=[("layers", None)])
    assert run_step(concat, parts, fields=[("layers", None)], index_unique="-")["adata"].obs_names.is_unique


def test_concat_checks_only_selected_arrays(base):
    x = [("layers", None)]
    drug = [("obs", "drug")]

    def part(**mode):
        return run_step(load_step, InputPaths(base), fields=x + drug, **mode)["adata"]

    lazy = {"a": part(lazy=x), "b": part(lazy=x)}
    assert isinstance(run_step(concat, lazy, fields=x, index_unique="-")["adata"].X, da.Array)
    mixed = {"a": part(backed=x), "b": part()}
    with pytest.raises(TypeError, match=r"\['\[a, layers, null\]'\] are backed"):
        run_step(concat, mixed, fields=x, index_unique="-")
    joined = run_step(concat, mixed, fields=drug, index_unique="-")["adata"]
    assert joined.X is None
    assert set(joined.obs) == {"drug", "part"}


def test_loading_and_writing_need_no_extra(tmp_path):
    code = f"""
import sys
sys.modules["scanpy"] = sys.modules["sklearn"] = sys.modules["squidpy"] = None
import anndata as ad, numpy as np, annchain, annchain_core
annchain_core.Plan({{"a": ad.AnnData(np.ones((2, 2)))}}, [{{"step":annchain.write,"inputs":{{"adata":"a"}},"target":{str(tmp_path / "a.zarr")!r}}}]).run()
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_written_store_holds_only_what_anndata_writes(adata, tmp_path):
    run_step(write_step, adata, target=(store := tmp_path / "s.zarr"), fields=[("layers", None)])
    adata.write_zarr(plain := tmp_path / "plain.zarr")
    assert dict(zarr.open_group(store, mode="r").attrs) == dict(zarr.open_group(plain, mode="r").attrs)


def test_a_string_column_is_written_as_it_is(adata, tmp_path):
    run_step(write_step, adata, target=(store := tmp_path / "s.zarr"), fields=[["obs", "drug"]])
    assert ad.read_zarr(store).obs["drug"].tolist() == adata.obs["drug"].tolist()


def test_the_write_never_replaces_an_existing_path(adata, tmp_path):
    (store := tmp_path / "taken.zarr").mkdir()
    (store / "theirs").write_text("x")
    with pytest.raises(FileExistsError):
        write_step.fn(adata, target=OutputPath(store))
    assert [p.name for p in store.iterdir()] == ["theirs"]


def test_a_sort_with_a_mask_that_keeps_nothing_raises(adata):
    adata.obs["keep"] = False
    with pytest.raises(ValueError, match="nothing selected along obs"):
        run_step(sort, adata, by=[["obs", "drug"]], mask=["obs", "keep"])


def test_sort_with_a_mask_is_select_then_sort(adata):
    adata.obs["keep"] = np.arange(adata.n_obs) % 3 != 0
    expected = run_step(sort, run_step(select, adata, mask=["obs", "keep"])["selected"], by=[["obs", "drug"]])["sorted"]
    got = run_step(sort, adata, by=[["obs", "drug"]], mask=["obs", "keep"])["sorted"]
    assert (got.obs_names == expected.obs_names).all() and (got.X != expected.X).nnz == 0


def test_sort_of_no_cells_is_empty(adata):
    assert run_step(sort, adata[:0].copy(), by=[["obs", "drug"]])["sorted"].n_obs == 0


@pytest.mark.parametrize(("target", "cls"), [(False, sp.csr_matrix), (True, ad.abc.CSRDataset)])
def test_a_sort_is_in_memory_or_backed_from_its_target(base, tmp_path, target, cls):
    read, seen = reader()
    sort_ = {"step": "anndata:sort", "inputs": {"adata": "adata"}, "by": [["obs", "drug"]]}
    sort_ |= {"target": str(tmp_path / "s.zarr")} if target else {}
    Plan(
        {"cells": InputPaths(base)}, [load(backed=[("layers", None)]), sort_, read | {"inputs": {"adata": "sorted"}}]
    ).run()
    assert isinstance(seen[0], cls)


def test_a_backed_csc_matrix_is_refused_by_a_sort_into_a_target(tmp_path, make_tissue):
    adata = make_tissue()
    adata.X = adata.X.tocsc()
    adata.write_zarr(tmp_path / "t.zarr")
    steps = [
        {"step": "anndata:load", "inputs": {"source": "t"}, "backed": [["layers", None]]},
        {"step": "anndata:sort", "inputs": {"adata": "adata"}, "by": [["obs", "split"]], "target": "s.zarr"},
    ]
    with pytest.raises(TypeError, match=r"\[layers, null\] is backed, a \w*CSCDataset"):
        Plan({"t": InputPaths(tmp_path / "t.zarr")}, steps).run()


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_a_backed_sparse_field_is_opened_under_zarrs_reading_nothing(tmp_path, make_tissue, reads, fmt):
    """Its arrays are opened at load, so a later step's reads go through zarrs whichever step reads it first."""
    adata = make_tissue()
    adata.X = adata.X.asformat(fmt)
    adata.write_zarr(store := tmp_path / "t.zarr")
    reads.clear()
    x = run_step(load_step, InputPaths(store), fields=[["layers", None]], backed=[["layers", None]])["adata"].X
    assert [n for p, n in reads if p in ("X/data", "X/indices")] == [0, 0]
    for part in (x._indices, x._data):  # anndata has no public accessor for them; indptr is a numpy array
        assert isinstance(part.async_array.codec_pipeline, ZarrsCodecPipeline)


def _chain(source: str, target=None, **load) -> list[dict]:
    """Sort the cells of ``obs["expressed"]``: in memory, or streamed into ``target`` in blocks of 4 KiB (many, the last one short)."""
    return [
        {"step": "anndata:load", "inputs": {"source": source}, **load},
        {
            "step": "anndata:sort",
            "inputs": {"adata": "adata"},
            "by": [["obs", "split"], ["obs", "sample"]],
            "mask": ["obs", "expressed"],
            "target": target,
            "budget": "4 KiB",
        },
    ]


def test_a_sort_into_a_target_writes_what_the_in_memory_sort_makes(tmp_path, make_tissue, reads):
    adata = make_tissue()
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["meta"] = pd.DataFrame({"depth": np.arange(adata.n_obs)}, index=adata.obs_names)
    adata.varm["pca"] = np.arange(adata.n_vars * 2.0).reshape(-1, 2)
    adata.uns["note"] = "kept"
    adata.uns["features"] = np.arange(3.0)  # an array outside X, layers and obsm stays in memory
    adata.obsp["graph"] = sp.random(adata.n_obs, adata.n_obs, density=0.01, format="csr", random_state=0)
    adata.obs["expressed"] = np.diff(adata.X.indptr) > 0
    adata.write_zarr(store := tmp_path / "t.zarr")
    memory = Plan({"t": InputPaths(store)}, _chain("t"), returns={"sorted": None}).run()["sorted"]
    target = tmp_path / "sorted.zarr"
    reads.clear()
    streamed = Plan(
        {"t": InputPaths(store)},
        _chain("t", str(target), backed=[["layers", None], ["layers", "counts"]]),
        returns={"sorted": None},
    ).run()["sorted"]
    assert isinstance(streamed.X, ad.abc.CSRDataset)
    for path in ("X/data", "layers/counts/data"):  # a block at a time, never all of it
        assert 0 < max(n for p, n in reads if p == path) < adata.X.nnz
    assert (streamed.obs_names == memory.obs_names).all()
    pd.testing.assert_frame_equal(streamed.obs, memory.obs, check_index_type=False)
    assert (streamed.X.to_memory() != memory.X).nnz == 0
    assert (streamed.layers["counts"].to_memory() != memory.layers["counts"]).nnz == 0
    np.testing.assert_array_equal(streamed.obsm["spatial"][...], memory.obsm["spatial"])
    np.testing.assert_array_equal(streamed.obsm["meta"]["depth"], memory.obsm["meta"]["depth"])
    np.testing.assert_array_equal(streamed.varm["pca"][...], adata.varm["pca"])
    assert streamed.uns["note"] == "kept"
    np.testing.assert_array_equal(streamed.uns["features"], adata.uns["features"])
    graph = streamed.obsp["graph"].to_memory()
    assert graph.nnz > 0 and (graph != memory.obsp["graph"]).nnz == 0
    keys = memory.obs["split"].astype(str) + "/" + memory.obs["sample"].astype(str)
    assert (keys != keys.shift()).sum() == keys.nunique()  # each (split, sample) is one run of rows
    assert memory.obs["expressed"].all() and memory.n_obs == (np.diff(adata.X.indptr) > 0).sum()


def test_a_sort_into_a_target_reorders_lazy_arrays(tmp_path, make_tissue):
    adata = make_tissue()
    adata.obs["expressed"] = np.diff(adata.X.indptr) > 0
    adata.obsp["g"] = sp.diags(np.arange(adata.n_obs, dtype=float), format="csr")
    adata.write_zarr(store := tmp_path / "t.zarr")
    inputs = {"t": InputPaths(store)}
    expected = Plan(inputs, _chain("t"), returns={"sorted": None}).run()["sorted"]
    steps = _chain("t", tmp_path / "sorted.zarr", lazy=[["layers", None], ["obsm", "spatial"], ["obsp", "g"]])
    actual = Plan(inputs, steps, returns={"sorted": None}).run()["sorted"]
    assert (actual.X.to_memory() != expected.X).nnz == 0
    np.testing.assert_array_equal(actual.obsm["spatial"][...], expected.obsm["spatial"])
    assert (actual.obsp["g"].to_memory() != expected.obsp["g"]).nnz == 0


def test_a_sort_into_a_target_refuses_backed_obsp(tmp_path, make_tissue):
    adata = make_tissue()
    adata.obsp["g"] = sp.random(adata.n_obs, adata.n_obs, density=0.01, format="csr", random_state=0)
    adata.write_zarr(store := tmp_path / "t.zarr")
    steps = [
        {"step": "anndata:load", "inputs": {"source": "t"}, "backed": [["obsp", "g"]]},
        {
            "step": "anndata:sort",
            "inputs": {"adata": "adata"},
            "by": [["obs", "split"], ["obs", "sample"]],
            "target": str(tmp_path / "s.zarr"),
        },
    ]
    with pytest.raises(TypeError, match=r"\[obsp, g\] is backed, a \w*CSRDataset"):
        Plan({"t": InputPaths(store)}, steps).run()
    assert not (tmp_path / "s.zarr").exists()


def test_a_sort_into_a_target_streams_a_dense_backed_array(tmp_path, make_tissue, reads):
    adata = make_tissue()
    adata.X = adata.X.toarray()
    adata.write_zarr(tmp_path / "t.zarr")
    steps = [
        {"step": "anndata:load", "inputs": {"source": "t"}, "backed": [["layers", None]]},
        {
            "step": "anndata:sort",
            "inputs": {"adata": "adata"},
            "by": [["obs", "split"], ["obs", "sample"]],
            "target": str(tmp_path / "s.zarr"),
            "budget": f"{97 * adata.n_vars * adata.X.dtype.itemsize} B",
        },
    ]
    reads.clear()
    streamed = Plan({"t": InputPaths(tmp_path / "t.zarr")}, steps, returns={"sorted": None}).run()["sorted"]
    assert max(n for p, n in reads if p == "X") == 97 * adata.n_vars  # blocks of 97 rows, as the budget allows
    expected = run_step(sort, adata, by=[["obs", "split"], ["obs", "sample"]])["sorted"]
    np.testing.assert_array_equal(streamed.X[...], expected.X)
    assert (streamed.obs_names == expected.obs_names).all()


def test_run_keeps_additions_local_and_shares_input_buffers(adata):
    plan = Plan({"adata": adata}, [mask()], returns={"adata": None})
    for _ in range(2):
        result = plan.run()["adata"]
        assert "picked" in result.obs and "picked" not in adata.obs
        assert np.shares_memory(result.X.data, adata.X.data)
        assert adata.X.data.flags.writeable


def test_an_alias_of_x_stays_read_only_at_its_last_use():
    cells = ad.AnnData(np.ones((2, 2)))

    @step("tests:alias_x", reads={"adata": [["layers", None]]}, writes={"adata": [["layers", "counts"]]})
    def alias(adata: ad.AnnData):
        return {("layers", "counts"): adata.X}

    @step("tests:change_counts", reads={"adata": [["layers", "counts"]]})
    def change(adata: ad.AnnData):
        counts = adata.layers["counts"]
        assert isinstance(counts, np.ndarray) and np.shares_memory(counts, cells.X)
        counts[0, 0] = 99

    steps = [{"step": s, "inputs": {"adata": "cells"}} for s in (alias, change)]
    with pytest.raises(ValueError, match="read-only"):
        Plan({"cells": cells}, steps).run()
    np.testing.assert_array_equal(cells.X, np.ones((2, 2)))


def test_dask_assignment_does_not_replace_the_callers_graph(adata):
    adata.X = da.from_array(adata.X.toarray(), chunks=(20, 6))
    graph = adata.X.dask
    given = HANDLER.select(adata, [("layers", None)])
    assert given.X.dask is graph
    given.X[0, 0] = -1
    assert adata.X.dask is graph
    assert adata.X[0, 0].compute() != -1


def test_partial_return_does_not_copy_unrelated_fields(adata):
    class Unused:
        def __deepcopy__(self, memo):
            raise AssertionError("unrequested metadata was copied")

    adata.uns["extra"] = {"value": Unused()}
    adata.raw = adata
    result = Plan({"adata": adata}, [mask()], returns={"adata": [["obs", "picked"]]}).run()["adata"]
    assert list(result.obs) == ["picked"]
    assert "picked" not in adata.obs
    assert adata.raw is not None


def test_an_intermediate_layer_is_released_before_the_next_step(adata):
    import gc
    import weakref

    buffers = []

    @step("tests:make_layer", reads={"adata": [["layers", None]]}, writes={"adata": [["layers", "tmp"]]})
    def make_layer(adata: ad.AnnData):
        assert isinstance(adata.X, sp.csr_matrix)
        x = adata.X.toarray()
        buffers.append(weakref.ref(x))
        return {("layers", "tmp"): x}

    @step("tests:summarize_layer", reads={"adata": [["layers", "tmp"]]}, writes={"adata": [["obs", "total"]]})
    def summarize(adata: ad.AnnData):
        assert buffers[0]() is not None
        tmp = adata.layers["tmp"]
        assert isinstance(tmp, np.ndarray)
        return {("obs", "total"): tmp.sum(axis=1)}

    @step("tests:check_release", reads={"adata": [["obs", "total"]]})
    def check_release(adata: ad.AnnData):
        gc.collect()  # AnnData containers can form cycles
        assert buffers[0]() is None

    steps = [{"step": s, "inputs": {"adata": "cells"}} for s in (make_layer, summarize, check_release)]
    result = Plan({"cells": adata}, steps, returns={"cells": [["obs", "total"]]}).run()["cells"]
    np.testing.assert_allclose(result.obs["total"], adata.X.toarray().sum(axis=1))
    assert result.obs_names.equals(adata.obs_names) and result.var_names.equals(adata.var_names)
    assert "tmp" not in adata.layers and "total" not in adata.obs


def test_a_lazy_result_still_computes_after_its_input_is_dropped(base, adata):
    @step("tests:lazy_double", reads={"adata": [["layers", None]]}, writes={"adata": [["layers", "twice"]]})
    def twice(adata: ad.AnnData):
        assert isinstance(adata.X, da.Array)
        return {("layers", "twice"): adata.X * 2}

    steps = [load(fields=[["layers", None]], lazy=[["layers", None]]), {"step": twice, "inputs": {"adata": "adata"}}]
    result = Plan({"cells": InputPaths(base)}, steps, returns={"adata": [["layers", "twice"]]}).run()["adata"]
    assert result.X is None
    assert isinstance(result.layers["twice"], da.Array)
    np.testing.assert_array_equal(result.layers["twice"].compute().toarray(), adata.X.toarray() * 2)
