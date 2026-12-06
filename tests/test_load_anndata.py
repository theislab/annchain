import re

import anndata as ad
import numpy as np
import pytest
import zarr

from annchain import AnnDataPort, Plan, PlanError, X, register_implementation, step
from annchain_anndata import load_anndata
from annchain.types import CSR_DATASET, NUMPY, SCIPY_CSR, ZARR_ARRAY, PathReference


def load(fields, impl="memory", **params):
    return {"step": "annchain:load_anndata", "inputs": {"source": "file"}, "impl": impl, "fields": fields, **params}


def test_explicit_eager_loader_matches_python_and_implicit_source(base, tmp_path):
    drug = ("obs", "drug")
    fields = [{"field": X, "form": SCIPY_CSR}, drug]
    shape = ad.read_zarr(base).shape

    @step("tests:inspect_loaded_counts", inputs={"adata": AnnDataPort(reads=[X, drug])}, impl="test")
    def inspect_counts(adata):
        assert adata.shape == shape
        assert list(adata.obs) == ["drug"]

    inspect = {"step": inspect_counts, "inputs": {"adata": "adata"}}
    # Serialize the loader plan alone so the YAML uses only built-in step names.
    file = tmp_path / "load.yml"
    Plan({"file": str(base)}, [load(fields)]).to_yaml(file)
    read = Plan.load(file)
    explicit = Plan(read.inputs, [*read.steps, inspect]).run()["adata"]
    implicit = Plan({"adata": base}, [inspect]).run()["adata"]
    direct = load_anndata(PathReference(base), fields=fields)
    for result in (explicit, direct):
        np.testing.assert_array_equal(result.X.toarray(), implicit.X.toarray())
        assert result.obs.equals(implicit.obs)


@pytest.mark.parametrize("sparse", [True, False])
def test_explicit_backed_loader_declares_the_selected_form(adata, tmp_path, sparse):
    form = CSR_DATASET if sparse else ZARR_ARRAY
    if not sparse:
        adata.X = adata.X.toarray()
    path = tmp_path / "cells.zarr"
    adata.write_zarr(path)
    fields = [{"field": X, "form": form}]

    @step("tests:inspect_backed_loader", inputs={"adata": AnnDataPort(reads=[X])}, impl="test")
    def inspect(adata):
        assert isinstance(adata.X, ad.abc.CSRDataset if sparse else zarr.Array)

    register_implementation(inspect, accepts={"adata": {X: form}})
    steps = [load(fields, "backed"), {"step": inspect, "inputs": {"adata": "adata"}}]
    Plan({"file": str(path)}, steps).run()


def test_explicit_loader_rejects_an_incompatible_handoff_and_str(base):
    @step("tests:explicit_load_dense_only", inputs={"adata": AnnDataPort(reads=[X])}, impl="test")
    def dense(adata):
        raise AssertionError("an incompatible reader must not run")

    register_implementation(dense, accepts={"adata": {X: NUMPY}})
    read = {"step": dense, "inputs": {"adata": "adata"}}
    plan = Plan({"file": str(base)}, [load([{"field": X, "form": CSR_DATASET}], "backed"), read])
    with pytest.raises(PlanError, match="incompatible with later readers"):
        plan.check()

    plan = Plan({"file": str(base)}, [load([{"field": X, "form": NUMPY}])])
    with pytest.raises(ValueError, match=r"scipy-csr.*load_anndata expected.*numpy"):
        plan.run()


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ([X, X], "selected more than once"),
        ([{"field": X}], "use {field, form}"),
        ([{"field": X, "form": CSR_DATASET}], "requests 'annchain:csr-dataset', expected one of"),
    ],
)
def test_explicit_loader_refuses_an_unclear_selection(base, fields, message):
    with pytest.raises(PlanError, match=re.escape(message)):
        Plan({"file": str(base)}, [load(fields)]).check()


def test_explicit_loader_reads_overlay_stores(base, tmp_path):
    overlay = tmp_path / "overlay.zarr"
    Plan(
        {"cells": base},
        [
            {
                "step": "annchain:add_mask",
                "inputs": {"adata": "cells"},
                "use": ["obs", "drug"],
                "values": ["d0"],
                "out": ["obs", "picked"],
            }
        ],
        {"cells": overlay},
    ).run()
    loaded = Plan({"file": str(base)}, [load([["obs", "picked"]], stores=[str(overlay)])]).run()["adata"]
    assert list(loaded.obs) == ["picked"]
