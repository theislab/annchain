import subprocess
import sys

import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import zarr
from annchain import Chain, InputPaths, Plan, PlanError, implementation, step
from annchain._step import bind
from annchain.fields import Field

from annchain_extra import concat, select, sort


def load(source="cells", **params):
    return {"step": "anndata:load", "inputs": {"source": source}, **params}


def write(target, fields, obj="adata"):
    return {
        "step": "anndata:write",
        "inputs": {"adata": obj},
        "target": str(target),
        "fields": fields,
    }


@step("tests:add_picked", default="pandas", reads={"adata": [["obs", "drug"]]}, writes={"adata": ["out"]})
def add_picked(adata: ad.AnnData, *, out: Field):
    """Whether each cell's drug is d0, as ``out``."""


@implementation(add_picked, name="pandas", accepts={}, produces={})
def _(adata, *, out):
    adata.obs[out[1]] = (adata.obs["drug"] == "d0").to_numpy()


def mask(out="picked", obj="adata"):
    return {"step": "tests:add_picked", "inputs": {"adata": obj}, "out": ["obs", out]}


def reader(accepts):
    """A step reading X that accepts ``accepts`` and records what it got."""
    seen = []

    @step(
        f"tests:reads_x_{len(accepts)}_{accepts[0].replace(':', '_')}",
        default="x",
        reads={"adata": [("layers", None)]},
    )
    def reads_x(adata: ad.AnnData): ...

    implementation(reads_x, name="x", accepts={"adata": {("layers", None): accepts}}, produces={})(
        lambda adata: seen.append(adata.X)
    )
    return {"step": reads_x, "inputs": {"adata": "adata"}}, seen


def test_load_reads_only_the_fields_asked_for(base, adata):
    loaded = Plan({"cells": InputPaths(base)}, [load(fields=[("layers", None), ["obs", "drug"]])]).run()["adata"]
    assert list(loaded.obs) == ["drug"] and loaded.obs_names.equals(adata.obs_names)
    np.testing.assert_array_equal(loaded.X.toarray(), adata.X.toarray())


def test_a_wide_obs_loads_without_fragmenting(adata, tmp_path):
    wide = pd.DataFrame({f"c{i}": np.full(adata.n_obs, i) for i in range(120)}, index=adata.obs_names)
    adata.obs = pd.concat([adata.obs, wide], axis=1)
    adata.write_zarr(path := tmp_path / "wide.zarr")
    assert list(Plan({"cells": InputPaths(path)}, [load(fields=[["obs"]])]).run()["adata"].obs) == list(adata.obs)


@pytest.mark.parametrize(
    ("mode", "form", "cls"),
    [
        ({}, "annchain:scipy-csr", object),
        ({"lazy": [("layers", None)]}, "annchain:dask-scipy-csr", da.Array),
        ({"backed": [("layers", None)]}, "anndata:csr-dataset", ad.abc.CSRDataset),
    ],
)
def test_each_field_is_read_eagerly_lazily_or_backed(base, mode, form, cls):
    read, seen = reader((form,))
    Plan({"cells": InputPaths(base)}, [load(fields=[("layers", None)], **mode), read]).run()
    assert isinstance(seen[0], cls)


def test_a_reader_of_another_form_is_found_before_loading(base):
    read, _ = reader(("annchain:numpy",))
    with pytest.raises(
        PlanError,
        match=r"'adata'\[layers, null\] is annchain:scipy-csr, expected \('annchain:numpy',\)",
    ):
        Plan({"cells": InputPaths(base)}, [load(fields=[("layers", None)]), read]).check()
    read, seen = reader(("annchain:zarr-array",))
    dense = base.parent / "dense.zarr"
    a = ad.read_zarr(base)
    a.X = a.X.toarray()
    a.write_zarr(dense)
    Plan({"cells": InputPaths(dense)}, [load(fields=[("layers", None)], backed=[("layers", None)]), read]).run()
    assert isinstance(seen[0], zarr.Array)


def test_a_selection_is_in_memory_before_anything_runs(base):
    read, _ = reader(("anndata:csr-dataset", "anndata:csc-dataset"))
    pick = {"step": "anndata:select", "inputs": {"adata": "adata"}, "outputs": {"selected": "picked"}, "names": ["c0"]}
    steps = [load(fields=[("layers", None)], backed=[("layers", None)]), pick, read | {"inputs": {"adata": "picked"}}]
    with pytest.raises(
        PlanError,
        match=r"'picked'\[layers, null\] is annchain:scipy-csr, expected \('anndata:csr-dataset', 'anndata:csc-dataset'\)",
    ):
        Plan({"cells": InputPaths(base)}, steps).check()


def test_a_column_is_loaded_as_a_series(base):
    @step("tests:reads_shared", default="anndata:series", reads={"adata": [["var", "shared"]]})
    def reads_shared(adata: ad.AnnData): ...

    for form in ("annchain:numpy", "anndata:series"):
        implementation(reads_shared, name=form, accepts={"adata": {("var", "shared"): form}}, produces={})(
            lambda adata: None
        )

    def plan(impl):
        steps = [load(fields=[["var", "shared"]]), {"step": reads_shared, "inputs": {"adata": "adata"}, "impl": impl}]
        return Plan({"cells": InputPaths(base)}, steps)

    with pytest.raises(PlanError, match=r"\[var, shared\] is anndata:series, expected \('annchain:numpy',\)"):
        plan("annchain:numpy").check()
    plan("anndata:series").run()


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
        ({"lazy": [[]]}, r"lazy names .*; only arrays \(X, layers, obsm, varm, obsp, varp\) can be read lazy"),
        ({"backed": [[]]}, r"backed names .*; only arrays \(X, layers, obsm, varm, obsp, varp\) can be read backed"),
        ({"fields": [["obsm", "pca"]]}, r"reads \['\[obsm, pca\]'\] of 'cells', which no input"),
        ({"fields": ["X"]}, "fields are JSON lists"),
    ],
)
def test_impossible_loads_are_refused(base, params, message):
    with pytest.raises(PlanError, match=message):
        Plan({"cells": InputPaths(base)}, [load(**params)]).check()


def test_an_h5ad_is_read_into_memory_only(adata, tmp_path):
    adata.write_h5ad(path := tmp_path / "cells.h5ad")
    assert Plan({"cells": InputPaths(path)}, [load(fields=[("layers", None)])]).run()["adata"].shape == adata.shape
    with pytest.raises(
        PlanError, match=r"\[layers, null\] is anndata:h5ad-csr-matrix; only arrays in zarr stores can be read backed"
    ):
        Plan({"cells": InputPaths(path)}, [load(fields=[("layers", None)], backed=[("layers", None)])]).check()


def test_a_written_store_is_read_after_its_base(base, tmp_path):
    store = tmp_path / "picked.zarr"
    Plan(
        {"cells": InputPaths(base)},
        [load(fields=[["obs", "drug"]]), mask(), write(store, [["obs", "picked"]])],
    ).run()
    assert set(ad.read_zarr(store).obs) == {"picked"}
    loaded = Plan({"cells": InputPaths([base, store])}, [load(fields=[["obs", "picked"], ("layers", None)])]).run()[
        "adata"
    ]
    assert loaded.obs["picked"].sum() == 20
    with pytest.raises(PlanError, match="is in both"):
        Plan({"cells": InputPaths([base, store, store])}, [load()]).check()


def test_a_store_combines_only_with_its_base(base, tmp_path, make):
    store = tmp_path / "picked.zarr"
    Plan(
        {"cells": InputPaths(base)},
        [load(fields=[["obs", "drug"]]), mask(), write(store, [["obs", "picked"]])],
    ).run()
    other = make()[:10].copy()
    other.write_zarr(other_base := tmp_path / "other.zarr")
    with pytest.raises(PlanError, match=r"picked.zarr has 220 obs and 6 var; its base .*other.zarr has 10 and 6"):
        Plan({"cells": InputPaths([other_base, store])}, [load()]).check()


def test_stores_are_checked_by_shape_only(base, tmp_path, make, monkeypatch):
    from annchain_extra import _io

    store = tmp_path / "picked.zarr"
    Plan(
        {"cells": InputPaths(base)},
        [load(fields=[["obs", "drug"]]), mask(), write(store, [["obs", "picked"]])],
    ).run()
    make()[::-1].copy().write_zarr(reversed_base := tmp_path / "reversed.zarr")
    both = {"cells": InputPaths([reversed_base, store])}
    with monkeypatch.context() as m:
        m.setattr(_io, "_names", lambda g, df: pytest.fail("the planner read names"))
        Plan(both, [load(fields=[["obs", "picked"]])]).check()
    assert Plan(both, [load(fields=[["obs", "picked"]])]).run()["adata"].n_obs == 220  # same shape: not refused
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


def test_a_whole_object_with_raw_is_refused(adata, tmp_path):
    adata.raw = adata
    adata.write_zarr(path := tmp_path / "raw.zarr")
    with pytest.raises(PlanError, match="AnnData.raw"):
        Plan({"cells": InputPaths(path)}, [load()]).check()


def test_a_lazy_field_is_written_as_it_is_computed(base, adata, tmp_path):
    Plan(
        {"cells": InputPaths(base)},
        [
            load(fields=[("layers", None)], lazy=[("layers", None)]),
            write(out := tmp_path / "out.zarr", [("layers", None)]),
        ],
    ).run()
    np.testing.assert_array_equal(ad.read_zarr(out).X.toarray(), adata.X.toarray())


def test_a_column_cannot_be_lazy_even_before_its_store_exists(tmp_path):
    with pytest.raises(ValueError, match=r"lazy names \['\[obs, picked\]'\]; only arrays"):
        bind("anndata:load", {"fields": [["obs", "picked"]], "lazy": [["obs", "picked"]]})


@pytest.mark.parametrize(
    ("name", "write", "read"), [("cells.zarr", "write_zarr", ad.read_zarr), ("cells.h5ad", "write_h5ad", ad.read_h5ad)]
)
def test_a_load_names_the_index_as_anndata_does(adata, tmp_path, name, write, read):
    from annchain_extra import load as load_step

    adata.obs.index.name = "cell"
    getattr(adata, write)(path := tmp_path / name)
    loaded, expected = load_step(InputPaths(path), fields=[("layers", None)]), read(path)
    assert [loaded.obs.index.name, loaded.var.index.name] == [expected.obs.index.name, expected.var.index.name]


def test_select_by_names_reorders_and_renames(adata):
    out = select(adata, axis="var", names=["m3", "m0", "m1"], rename={"m0": "CD41"})
    assert list(out.var_names) == ["m3", "CD41", "m1"]
    assert adata.n_vars == 6  # the input is untouched
    np.testing.assert_array_equal(out.X.toarray()[:, 1], adata.X.toarray()[:, 0])
    assert list(select(adata, axis="var", mask=["var", "shared"]).var_names) == [
        "m0",
        "m1",
        "m3",
        "m5",
    ]
    with pytest.raises(KeyError, match="not selected"):
        select(adata, axis="var", names=["m0"], rename={"m1": "x"})
    with pytest.raises(ValueError, match="repeat"):
        select(adata, axis="var", names=["m0", "m1"], rename={"m0": "m1"})


@pytest.mark.filterwarnings("ignore:Observation names are not unique")
def test_a_mask_selects_by_position_when_names_repeat(adata):
    adata.obs_names = ["c"] * adata.n_obs
    adata.obs["first"] = np.arange(adata.n_obs) < 3
    assert select(adata, mask=["obs", "first"]).n_obs == 3


def test_a_step_cannot_change_what_it_read(adata):
    @step("tests:scale_in_place", default="x", reads={"adata": [("layers", None)]})
    def scale_in_place(adata: ad.AnnData): ...

    implementation(scale_in_place, name="x", accepts={}, produces={})(lambda adata: adata.X.data.__imul__(2))
    before = adata.X.copy()
    with pytest.raises(ValueError, match="read-only"):
        scale_in_place(adata)
    assert (adata.X != before).nnz == 0


def test_concat_takes_a_dict_of_anndata(make):
    joined = concat({"a": make()[:30].copy(), "b": make()[30:50].copy()}, label="donor", index_unique="-")
    assert joined.obs["donor"].value_counts().to_dict() == {"a": 30, "b": 20}


def test_a_collection_reads_a_field_of_every_member(make):
    @step("tests:count_each", default="x", reads={"parts": [["obs", "x"]]})
    def count_each(parts: dict[str, ad.AnnData]): ...

    implementation(count_each, name="x", accepts={}, produces={})(lambda parts: None)
    a = make()[:30].copy()
    a.obs["x"] = 1
    with pytest.raises(PlanError, match=r"reads \['\[b, obs, x\]'\] of 'parts'"):
        count_each({"a": a, "b": make()[30:50].copy()})
    with pytest.raises(PlanError, match="'adata' is of type dict; the step takes anndata:anndata"):
        select({"a": a}, names=["c0"])


def test_sort_is_stable_and_checks_its_columns():
    adata = ad.AnnData(obs={"g": [2, 1, 2, 1]}, var={"v": [0]}, X=np.arange(4.0)[:, None])
    adata.obs_names = ["a", "b", "c", "d"]
    assert list(sort(adata, by=[["obs", "g"]]).obs_names) == ["b", "d", "a", "c"]
    for by, message in (
        ([], r"by names columns, such as \[\[obs, batch\]\]"),
        ([["obs"]], r"by names columns, such as \[\[obs, batch\]\]"),
        ([["obs", "g"], ["var", "v"]], "by names columns of one axis, obs or var"),
        ([["obsm", "g"]], "by names columns of one axis, obs or var"),
    ):
        with pytest.raises(PlanError, match=message):
            sort(adata, by=by)


def test_a_selection_mask_names_one_field():
    with pytest.raises(ValueError, match="mask is one field"):
        bind("anndata:select", {"mask": ["obs"]})
    with pytest.raises(TypeError, match=r"names is a list of names, e.g. \['m0'\]"):
        bind("anndata:select", {"names": "m0"})


def test_concat_keeps_what_every_member_has_and_checks_join(make):
    a, b = make()[:30].copy(), make()[30:50].copy()
    for m in (a, b):
        m.varm["loadings"] = np.arange(12.0).reshape(6, 2)
        m.uns["kept"] = "same"
    b.uns["dropped"] = "b only"
    joined = concat({"a": a, "b": b})
    assert list(joined.var["shared"]) == list(a.var["shared"])
    np.testing.assert_array_equal(joined.varm["loadings"], a.varm["loadings"])
    assert dict(joined.uns) == {"kept": "same"}
    with pytest.raises(PlanError, match="join is inner or outer"):
        concat({"a": a, "b": b}, join="left")


@pytest.mark.parametrize("name", ["out.h5ad", "out.h5"])
def test_a_write_to_an_h5ad_target_is_refused(base, tmp_path, name):
    with pytest.raises(PlanError, match="writes a zarr store"):
        Plan(
            {"cells": InputPaths(base)}, [load(fields=[("layers", None)]), write(tmp_path / name, [("layers", None)])]
        ).check()


def test_concat_refuses_repeated_obs_names_unless_made_unique(make):
    parts = {"a": make()[:30].copy(), "b": make()[:30].copy()}
    with pytest.raises(ValueError, match=r"obs names repeat across parts, e.g. \['c0'.*index_unique"):
        concat(parts)
    assert concat(parts, index_unique="-").obs_names.is_unique


def test_concat_takes_in_memory_and_lazy_members_not_backed_ones(base):
    from annchain_extra import load as load_step

    def part(**mode):
        return load_step(InputPaths(base), fields=[("layers", None)], **mode)

    lazy = {"a": part(lazy=[("layers", None)]), "b": part(lazy=[("layers", None)])}
    assert isinstance(concat(lazy, index_unique="-").X, da.Array)
    with pytest.raises(PlanError, match=r"'parts'\[a, layers, null\] is anndata:csr-dataset"):
        concat({"a": part(backed=[("layers", None)]), "b": part()}, index_unique="-")
    frames = {"a": part(), "b": part()}
    for m in frames.values():
        m.obsm["df"] = pd.DataFrame({"x": range(m.n_obs)}, index=m.obs_names)
    assert concat(frames, index_unique="-").obsm["df"].shape == (440, 1)


def test_loading_and_writing_need_neither_scanpy_nor_scikit_learn(tmp_path):
    code = f"""
import sys
sys.modules["scanpy"] = sys.modules["sklearn"] = None
import anndata as ad, numpy as np, annchain_extra
annchain_extra.write(ad.AnnData(np.ones((2, 2))), target={str(tmp_path / "a.zarr")!r})
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_written_store_holds_only_what_anndata_writes(adata, tmp_path):
    from annchain_extra import write as write_step

    write_step(adata, target=(store := tmp_path / "s.zarr"), fields=[("layers", None)])
    adata.write_zarr(plain := tmp_path / "plain.zarr")
    assert dict(zarr.open_group(store, mode="r").attrs) == dict(zarr.open_group(plain, mode="r").attrs)


def test_a_string_column_is_written_as_it_is(adata, tmp_path):
    from annchain_extra import write as write_step

    write_step(adata, target=(store := tmp_path / "s.zarr"), fields=[["obs", "drug"]])
    assert ad.read_zarr(store).obs["drug"].tolist() == adata.obs["drug"].tolist()
