from copy import deepcopy

import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from annchain_core import InputPaths, Plan, PlanError, get_step, step
from anndata.acc import A, LayerAcc, MapAcc, MultiAcc
from scipy.sparse import issparse

from annchain import (
    SameRepresentationAs,
    concat,
    load,
    log1p,
    normalize_total,
    preflight,
    representations,
    select,
    select_fields,
    sort,
)

X = ("layers", None)


def read(**params):
    return {"step": load, "inputs": {"source": "raw"}, "outputs": {"adata": "cells"}, **params}


@representations(accepts={"use": {"memory"}})
@step("tests:memory_only", reads={"adata": ["use"]})
def memory_only(adata: ad.AnnData, *, use: LayerAcc):
    if not isinstance(adata[use], np.ndarray) and not issparse(adata[use]):
        raise TypeError("expected an in-memory array")


def memory_read(use=X, name="cells"):
    return {"step": memory_only, "inputs": {"adata": name}, "use": use}


@pytest.mark.parametrize("op", [normalize_total, log1p])
@pytest.mark.parametrize("mode", ["lazy", "backed"])
def test_load_prefix_and_renamed_selection_survive_deepcopy(base, op, mode):
    pick = {"step": select_fields, "inputs": {"adata": "cells"}, "keep": [A.X]}
    transform = {"step": op, "inputs": {"adata": "selected"}, "use": A.X, "out": ["layers", "norm"]}
    steps = [read(**{mode: [["layers"]]}), pick, transform, memory_read(["layers", "norm"], "selected")]
    plan = Plan({"raw": InputPaths(base)}, deepcopy(steps))
    plan.check()
    error = (
        rf"step 3 .*{op.name}.*backed from step 1 .*load"
        if mode == "backed"
        else rf"step 4 .*lazy from step 3 .*{op.name}"
    )
    with pytest.raises(PlanError, match=error):
        plan.run(preflight=preflight)


def test_checks_only_the_requested_field_without_computing(adata):
    adata.layers["counts"] = da.ones(adata.shape)
    p = Plan({"cells": adata}, [memory_read(["layers", "counts"])])
    with pytest.raises(PlanError, match="lazy from plan input"):
        p.check(preflight=preflight)
    Plan({"cells": adata}, [memory_read()]).check(preflight=preflight)
    # Inspecting a view may read the parent.
    Plan({"cells": adata[:5]}, [memory_read(["layers", "counts"])]).check(preflight=preflight)


def test_decorated_write_supplies_a_representation(adata):
    @representations(produces={"out": "lazy"})
    @step("tests:defer", reads={"adata": [["layers", None]]}, writes={"adata": ["out"]})
    def defer(adata: ad.AnnData, *, out: LayerAcc):
        return {"out": da.from_array(adata.X)}

    assert get_step("tests:defer") is defer
    create = {"step": defer, "inputs": {"adata": "cells"}, "out": A.layers["new"]}
    p = Plan({"cells": adata}, [create, memory_read(A.layers["new"])])
    with pytest.raises(PlanError, match="lazy from step 1 .*tests:defer"):
        p.check(preflight=preflight)


@pytest.mark.parametrize("slot_first", [False, True])
def test_specific_write_keeps_its_mode_in_either_order(slot_first):
    writes = [["layers"], "out"] if slot_first else ["out", ["layers"]]

    @representations(produces={"out": "lazy"})
    @step(f"tests:write_slot_first_{slot_first}", writes={"adata": writes})
    def create(adata: ad.AnnData, *, out: LayerAcc):
        return {"out": da.ones(adata.shape), ("layers", "other"): np.ones(adata.shape)}

    write = {"step": create, "inputs": {"adata": "cells"}, "out": A.X}
    consume = memory_read()
    with pytest.raises(PlanError, match="lazy from step 1"):
        Plan({"cells": ad.AnnData(shape=(2, 2))}, [write, consume]).check(preflight=preflight)


@representations(produces={"out": SameRepresentationAs("use")})
@step("tests:alias_layer", reads={"adata": ["use"]}, writes={"adata": ["out"]})
def alias_layer(adata: ad.AnnData, *, use: LayerAcc, out: LayerAcc):
    return {"out": adata[use]}


def alias(use=X):
    return {"step": alias_layer, "inputs": {"adata": "cells"}, "use": use, "out": A.layers["alias"]}


@pytest.mark.parametrize("mode", ["lazy", "backed"])
def test_same_representation_follows_the_read_even_without_accepts(base, mode):
    steps = [read(**{mode: [X]}), alias(), memory_read(A.layers["alias"])]
    with pytest.raises(PlanError, match=rf"alias.*{mode} from step 2 .*alias_layer"):
        Plan({"raw": InputPaths(base)}, steps).check(preflight=preflight)


def test_same_representation_follows_memory_into_a_renamed_output(adata):
    @representations(produces={"result": SameRepresentationAs("use")})
    @step("tests:forward_x", reads={"data": ["use"]}, outputs={"result": (ad.AnnData, [X])})
    def forward(data: ad.AnnData, *, use: LayerAcc):
        return ad.AnnData(data[use])

    @representations(accepts={"use": {"lazy"}})
    @step("tests:lazy_only", reads={"adata": ["use"]})
    def lazy_only(adata: ad.AnnData, *, use: LayerAcc): ...

    steps = [
        {"step": forward, "inputs": {"data": "a"}, "use": A.X, "outputs": {"result": "b"}},
        {"step": lazy_only, "inputs": {"adata": "b"}, "use": X},
    ]
    with pytest.raises(PlanError, match="memory from step 1 .*forward_x.*expected lazy"):
        Plan({"a": adata}, steps).check(preflight=preflight)


@step("tests:plugin", reads={"adata": [X]}, writes={"adata": ["out"]}, outputs={"result": (ad.AnnData, [X])})
def plugin(adata: ad.AnnData, *, out: LayerAcc, materialize: bool = False):
    assert isinstance(adata.X, da.Array)
    x = adata.X.compute() if materialize else adata.X
    return {"out": x}, ad.AnnData(x)


@pytest.mark.parametrize("materialize", [False, True])
@pytest.mark.parametrize(
    "downstream",
    [[alias(["layers", "new"]), memory_read(A.layers["alias"])], [memory_read(name="result")]],
    ids=["write", "output"],
)
def test_plugin_without_representations_defers_to_runtime(base, materialize, downstream):
    write = {"step": plugin, "inputs": {"adata": "cells"}, "out": ["layers", "new"], "materialize": materialize}
    steps = [read(lazy=[["layers"]]), write, *downstream]
    plan = Plan({"raw": InputPaths(base)}, steps)
    plan.check(preflight=preflight)
    if materialize:
        plan.run(preflight=preflight)
    else:
        with pytest.raises(TypeError, match="expected an in-memory array"):
            plan.run(preflight=preflight)


def test_plugin_preserves_known_representation_of_untouched_fields(base):
    write = {"step": plugin, "inputs": {"adata": "cells"}, "out": ["layers", "new"]}
    steps = [read(lazy=[X]), write, memory_read()]
    with pytest.raises(PlanError, match="lazy from step 1"):
        Plan({"raw": InputPaths(base)}, steps).check(preflight=preflight)


@pytest.mark.parametrize("op", [select, sort])
def test_materialized_output_can_feed_memory_only_step(base, op):
    middle = {"step": op, "inputs": {"adata": "cells"}}
    if op is sort:
        middle["by"] = [["obs", "drug"]]
    result = next(iter(op.outputs))
    steps = [read(lazy=[X]), middle, memory_read(name=result)]
    Plan({"raw": InputPaths(base)}, steps).check(preflight=preflight)


@representations(accepts={"fields": {"lazy"}})
@step("tests:lazy_or_metadata", reads={"adata": ["fields"]})
def lazy_or_metadata(adata: ad.AnnData, *, fields: list[LayerAcc | MultiAcc]):
    assert all(isinstance(adata[f], da.Array | pd.DataFrame) for f in fields)


def test_slot_write_does_not_assign_an_array_mode_to_metadata(adata):
    @representations(produces={"out": "memory"})
    @step("tests:mixed_slot", writes={"adata": ["out"]})
    def mixed(adata: ad.AnnData, *, out: MapAcc):
        return {("obsm", "meta"): adata.obs.copy(), ("obsm", "embedding"): np.ones((adata.n_obs, 2))}

    write = {"step": mixed, "inputs": {"adata": "cells"}, "out": ["obsm"]}
    consume = {"step": lazy_or_metadata, "inputs": {"adata": "cells"}, "fields": [["obsm", "meta"]]}
    Plan({"cells": adata}, [write, consume]).run(preflight=preflight)


@pytest.mark.parametrize("use", [X, ("layers", "other")])
def test_slot_write_leaves_both_template_and_other_fields_unknown(use):
    @representations(produces={"out": "lazy"})
    @step(f"tests:slot_{use[1]}", writes={"adata": ["out", X]})
    def create(adata: ad.AnnData, *, out: MapAcc):
        return {X: da.ones(adata.shape), ("layers", "other"): da.ones(adata.shape)}

    write = {"step": create, "inputs": {"adata": "cells"}, "out": ["layers"]}
    consume = memory_read(use)
    Plan({"cells": ad.AnnData(shape=(2, 2))}, [write, consume]).check(preflight=preflight)


@pytest.mark.parametrize(("op", "name"), [(load, "cells"), (select, "selected"), (sort, "sorted")])
def test_output_array_defaults_skip_dataframes(adata, tmp_path, op, name):
    adata.obsm["meta"] = adata.obs.copy()
    adata.varm["meta"] = adata.var.copy()
    adata.write_zarr(path := tmp_path / "cells.zarr")
    steps = [read(lazy=[X])]
    fields = [["obsm", "meta"], ["varm", "meta"]]
    if op is load:
        fields.append(X)
    else:
        params = {"by": [["obs", "drug"]]} if op is sort else {}
        steps.append({"step": op, "inputs": {"adata": "cells"}, **params})
    steps.append({"step": lazy_or_metadata, "inputs": {"adata": name}, "fields": fields})
    Plan({"raw": InputPaths(path)}, steps).run(preflight=preflight)


def test_backed_member_is_checked_only_when_read(base, adata):
    join = {"step": concat, "inputs": {"parts": {"a": "cells", "b": "other"}}, "fields": [X]}
    inputs = {"raw": InputPaths(base), "other": adata}
    with pytest.raises(PlanError, match="concat.*cells.*backed"):
        Plan(inputs, [read(backed=[X]), join]).check(preflight=preflight)
    join["fields"] = [["obs", "drug"]]
    Plan(inputs, [read(backed=[X]), join]).check(preflight=preflight)


@pytest.mark.parametrize(
    ("case", "options", "error"),
    [
        ("read", {"accepts": {"typo": {"lazy"}}}, "invalid accepts"),
        ("write", {"produces": {"out": "typo"}}, "invalid produces"),
        ("source", {"produces": {"out": SameRepresentationAs("out")}}, "must name a read parameter"),
    ],
)
def test_invalid_representation_declarations(case, options, error):
    @step(f"tests:invalid_rep_{case}", writes={"adata": ["out"]})
    def invalid(adata: ad.AnnData, *, out: LayerAcc): ...

    with pytest.raises(ValueError, match=error):
        representations(**options)(invalid)


def test_produces_cannot_name_both_a_write_and_an_output():
    @step("tests:ambiguous_output", writes={"adata": ["out"]}, outputs={"out": ad.AnnData})
    def ambiguous(adata: ad.AnnData, *, out: LayerAcc): ...

    with pytest.raises(ValueError, match="'out'.*both a write parameter and an output"):
        representations(produces={"out": "lazy"})(ambiguous)


def test_new_output_is_checked_under_its_plan_name(adata):
    @representations(produces={"result": "lazy"})
    @step("tests:lazy_output", outputs={"result": (ad.AnnData, [X, ["layers"]])})
    def create(adata: ad.AnnData):
        x = da.from_array(adata.X)
        return ad.AnnData(x, layers={"other": x})

    make = {"step": create, "inputs": {"adata": "input"}, "outputs": {"result": "cells"}}
    with pytest.raises(PlanError, match="cells.*lazy from step 1"):
        Plan({"input": adata}, [make, memory_read()]).check(preflight=preflight)
    consume = memory_read(["layers", "other"])
    Plan({"input": adata}, [make, consume]).check(preflight=preflight)


@pytest.mark.parametrize("mode", ["memory", "lazy", "backed"])
def test_sort_into_a_target_feeds_backed_x_to_the_next_step(adata, base, tmp_path, mode):
    if mode != "memory":
        adata = Plan({"raw": InputPaths(base)}, [read(**{mode: [X]})], returns={"cells": None}).run()["cells"]
    target = tmp_path / "sorted.zarr"
    middle = {"step": sort, "inputs": {"adata": "cells"}, "by": [["obs", "drug"]], "target": target}
    consume = {"step": log1p, "inputs": {"adata": "sorted"}, "use": X, "out": ["layers", "log"]}
    with pytest.raises(PlanError, match="backed from step 1 .*sort"):
        Plan({"cells": adata}, [deepcopy(middle), consume]).run(preflight=preflight)
    assert not target.exists()


def test_sort_into_a_target_keeps_string_layers_in_memory(adata, tmp_path):
    adata.layers["calls"] = np.full(adata.shape, "a")
    adata.write_zarr(path := tmp_path / "cells.zarr")
    middle = {"step": sort, "inputs": {"adata": "cells"}, "by": [["obs", "drug"]], "target": tmp_path / "sorted.zarr"}
    join = {"step": concat, "inputs": {"parts": {"one": "sorted"}}, "fields": [["layers", "calls"]]}
    plan = Plan({"raw": InputPaths(path)}, [read(), middle, join], returns={"adata": None})
    result = plan.run(preflight=preflight)
    np.testing.assert_array_equal(result["adata"].layers["calls"], adata.layers["calls"])


def test_recreated_slot_forgets_dropped_fields(base):
    @step("tests:new_layers", writes={"adata": [["layers"]]})
    def create(adata: ad.AnnData):
        return {X: np.ones(adata.shape)}

    drop = {"step": select_fields, "inputs": {"adata": "cells"}, "drop": [["layers"]]}
    add = {"step": create, "inputs": {"adata": "selected"}}
    steps = [read(lazy=[X]), drop, add, memory_read(name="selected")]
    Plan({"raw": InputPaths(base)}, steps).check(preflight=preflight)
