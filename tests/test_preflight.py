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
    with pytest.raises(PlanError, match=error) as exc:
        plan.run(preflight=preflight)
    assert len(str(exc.value).splitlines()) == 1  # A rejected input cannot determine the next step's mode.


def test_checks_only_the_requested_field_without_computing(adata):
    adata.layers["counts"] = da.ones(adata.shape)
    p = Plan({"cells": adata}, [memory_read(["layers", "counts"])])
    with pytest.raises(PlanError, match="lazy from plan input"):
        p.check(preflight=preflight)
    Plan({"cells": adata}, [memory_read()]).check(preflight=preflight)
    # Inspecting a view may read the parent.
    Plan({"cells": adata[:5]}, [memory_read(["layers", "counts"])]).check(preflight=preflight)


@pytest.mark.parametrize(
    ("case", "writes"), [("alone", ["out"]), ("last", [["layers"], "out"]), ("first", ["out", ["layers"]])]
)
def test_specific_write_keeps_its_mode_in_either_order(case, writes):
    @representations(produces={"out": "lazy"})
    @step(f"tests:write_{case}", writes={"adata": writes})
    def create(adata: ad.AnnData, *, out: LayerAcc):
        return {"out": da.ones(adata.shape)}

    assert get_step(create.name) is create
    write = {"step": create, "inputs": {"adata": "cells"}, "out": A.layers["new"]}
    with pytest.raises(PlanError, match="lazy from step 1 .*tests:write"):
        Plan({"cells": ad.AnnData(shape=(2, 2))}, [write, memory_read(A.layers["new"])]).check(preflight=preflight)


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
    Plan({"cells": ad.AnnData(shape=(2, 2))}, [write, memory_read(use)]).check(preflight=preflight)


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
    inputs = {"raw": InputPaths(path)}
    Plan(inputs, steps).run(preflight=preflight)
    if op is not load:
        fields.append(X)
        with pytest.raises(PlanError, match="memory from step 2"):
            Plan(inputs, steps).check(preflight=preflight)


def test_backed_member_is_checked_only_when_read(base, adata):
    join = {"step": concat, "inputs": {"parts": {"a": "cells", "b": "other"}}, "fields": [X]}
    inputs = {"raw": InputPaths(base), "other": adata}
    with pytest.raises(PlanError, match="concat.*cells.*backed"):
        Plan(inputs, [read(backed=[X]), join]).check(preflight=preflight)
    join["fields"] = [["obs", "drug"]]
    Plan(inputs, [read(backed=[X]), join]).check(preflight=preflight)


@step("tests:invalid_rep", writes={"adata": ["out", "both"]}, outputs={"both": ad.AnnData})
def invalid(adata: ad.AnnData, *, out: LayerAcc, both: LayerAcc): ...


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"accepts": {"typo": {"lazy"}}}, "invalid accepts"),
        ({"produces": {"out": "typo"}}, "invalid produces"),
        ({"produces": {"out": SameRepresentationAs("out")}}, "must name a read parameter"),
        ({"produces": {"both": "lazy"}}, "'both'.*both a write parameter and an output"),
    ],
)
def test_invalid_representation_declarations(options, error):
    with pytest.raises(ValueError, match=error):
        representations(**options)(invalid)


@pytest.mark.parametrize(("rule", "mode"), [("lazy", "lazy"), (SameRepresentationAs("use"), "memory")])
def test_new_output_is_checked_under_its_plan_name(adata, rule, mode):
    @representations(produces={"result": rule})
    @step(f"tests:forward_{mode}", reads={"data": ["use"]}, outputs={"result": (ad.AnnData, [X, ["layers"]])})
    def forward(data: ad.AnnData, *, use: LayerAcc):
        x = da.from_array(data[use]) if mode == "lazy" else data[use]
        return ad.AnnData(x, layers={"other": x})

    make = {"step": forward, "inputs": {"data": "input"}, "use": A.X, "outputs": {"result": "cells"}}
    lazy_read = {"step": lazy_or_metadata, "inputs": {"adata": "cells"}, "fields": [X]}
    reader = memory_read() if mode == "lazy" else lazy_read
    with pytest.raises(PlanError, match=f"cells.*{mode} from step 1"):
        Plan({"input": adata}, [make, reader]).check(preflight=preflight)
    if mode == "lazy":
        Plan({"input": adata}, [make, memory_read(["layers", "other"])]).check(preflight=preflight)


@pytest.mark.parametrize("mode", ["memory", "lazy", "backed", "normalized"])
def test_sort_into_a_target_rejects_a_backed_read_before_writing(adata, base, tmp_path, mode):
    target = tmp_path / "sorted.zarr"
    inputs = {"cells": adata} if mode == "memory" else {"raw": InputPaths(base)}
    steps, use = [], X
    if mode == "normalized":
        use = ("layers", "norm")
        steps = [read(lazy=[X]), {"step": normalize_total, "inputs": {"adata": "cells"}, "use": X, "out": use}]
    elif mode != "memory":
        steps = [read(**{mode: [X]})]
    middle = {"step": sort, "inputs": {"adata": "cells"}, "by": [["obs", "drug"]], "target": target}
    consume = {"step": log1p, "inputs": {"adata": "sorted"}, "use": use, "out": ["layers", "log"]}
    with pytest.raises(PlanError, match=rf"backed from step {len(steps) + 1} .*sort"):
        Plan(inputs, [*steps, middle, consume]).run(preflight=preflight)
    assert not target.exists()


@pytest.mark.parametrize("from_file", [True, False])
def test_sort_into_a_target_keeps_string_layers_in_memory(adata, tmp_path, from_file):
    adata.layers["calls"] = np.full(adata.shape, "a")
    adata.write_zarr(path := tmp_path / "cells.zarr")
    middle = {"step": sort, "inputs": {"adata": "cells"}, "by": [["obs", "drug"]], "target": tmp_path / "sorted.zarr"}
    join = {"step": concat, "inputs": {"parts": {"one": "sorted"}}, "fields": [["layers", "calls"]]}
    inputs = {"raw": InputPaths(path)} if from_file else {"cells": adata}
    steps = [read(), middle, join] if from_file else [middle, join]
    plan = Plan(inputs, steps, returns={"adata": None})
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
