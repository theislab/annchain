import anndata as ad
import pytest
from annchain import Plan, PlanError, get_step

from annchain_anndata import collect


def test_collect_returns_each_part_with_the_fields_kept(make):
    a, b = make(), make()
    a.obsm["pca"] = b.obsm["pca"] = a.X.toarray()[:, :2]
    got = collect({"hid": a, "sakurai": b}, keep=[["obs"], ["obsm"]], drop=[["obsm", "pca"]])
    assert set(got) == {"hid", "sakurai"}
    assert list(got["hid"].obs) == ["drug"]
    assert list(got["sakurai"].obsm) == []


def test_a_plan_returns_several_anndata(tmp_path, base, make):
    make().write_zarr(other := tmp_path / "other.zarr")
    plan = Plan.from_dict(
        {
            "inputs": {"hid": str(base), "sakurai": str(other)},
            "steps": [
                {"step": "anndata:load", "inputs": {"source": "hid"}, "outputs": {"adata": "hid_cells"}},
                {"step": "anndata:load", "inputs": {"source": "sakurai"}, "outputs": {"adata": "sakurai_cells"}},
                {
                    "step": "anndata:collect",
                    "inputs": {"parts": {"hid": "hid_cells", "sakurai": "sakurai_cells"}},
                    "keep": [["obs", "drug"], ["layers", None]],
                    "outputs": {"collected": "panels"},
                },
            ],
        }
    )
    panels = plan.run()["panels"]
    assert set(panels) == {"hid", "sakurai"}
    assert all(isinstance(p, ad.AnnData) and list(p.obs) == ["drug"] for p in panels.values())


def test_a_later_read_of_a_dropped_field_is_refused(base):
    plan = Plan.from_dict(
        {
            "inputs": {"cells": str(base)},
            "steps": [
                {"step": "anndata:load", "inputs": {"source": "cells"}},
                {"step": "anndata:collect", "inputs": {"parts": {"a": "adata"}}, "keep": [["obs", "drug"]]},
                {
                    "step": "anndata:collect",
                    "inputs": {"parts": "collected"},
                    "keep": [["layers", None]],
                    "outputs": {"collected": "again"},
                },
            ],
        }
    )
    with pytest.raises(PlanError, match=r"reads \['\[layers, null\]'\] of 'collected\[a\]'"):
        plan.check()


def test_drop_outside_keep_is_refused():
    with pytest.raises(ValueError, match="drop names"):
        get_step("anndata:collect").bind({"keep": [["obs", "drug"]], "drop": [["obsm", "pca"]]})
