import warnings

import numpy as np
import pandas as pd
import pytest
from annchain import PlanError
from annchain._step import bind

from annchain_extra import add_mask, add_materialized, add_pca, add_split_labels, add_whitening, materialize
from annchain_extra._fields import in_memory
from annchain_extra._labels import assign


def test_split_labels_hold_out_whole_groups(adata):
    add_mask(adata, use=["obs", "drug"], values=["control"], out=["obs", "is_control"])
    add_split_labels(adata, group_by=[["obs", "drug"]], shared=["obs", "is_control"], out=["obs", "split"], seed=1)
    per_drug = adata.obs.groupby("drug", observed=True)["split"].agg(lambda s: set(s.astype(str)))
    assert all(len(labels) == 1 for labels in per_drug)
    assert per_drug["control"] == {"all"}
    assert sorted(label for (label,) in per_drug.drop("control")) == [
        "test",
        "test",
    ] + ["train"] * 7 + ["val"]


def test_a_mask_of_the_other_axis_is_refused(adata):

    with pytest.raises(PlanError, match="mask_obs is a obs field"):
        add_pca(adata, use=("layers", None), out=["obsm", "pca"], mask_obs=["var", "shared"])


def test_mask_values_are_a_list_not_a_string():
    with pytest.raises(TypeError, match=r"values is a list of values, e.g. \['d0'\]"):
        bind("anndata:add_mask", {"use": ["obs", "drug"], "values": "d0", "out": ["obs", "m"]})


def test_mask_values_match_by_value(adata):
    adata.obs["dose"] = pd.array(np.repeat(np.arange(11), 20), dtype="Int64")
    adata.obs.loc["c0", "dose"] = pd.NA
    add_mask(adata, use=["obs", "dose"], values=[0.0], out=["obs", "m"])
    assert adata.obs["m"].to_numpy().nonzero()[0].tolist() == list(range(1, 20))
    with pytest.raises(ValueError, match=r"has no value \['0'\]"):
        add_mask(adata, use=["obs", "dose"], values=["0"], out=["obs", "m2"])


def test_split_fractions_round_to_the_nearest_group():
    labels = list(assign([f"g{i}" for i in range(100)], test_frac=0.29, val_frac=0.1).values())
    assert (labels.count("test"), labels.count("val")) == (29, 10)
    with pytest.raises(ValueError, match="too few"):
        assign(["a", "b", "c"], test_frac=0.5, val_frac=0.49)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"test_frac": 0.7, "val_frac": 0.5}, "nothing to train on"),
        ({"test_frac": -0.1}, r"fractions are not negative: test_frac=-0.1, val_frac=0.1"),
        (
            {"group_by": [["obs", "drug"]], "test": ["d0", "d1"], "val": ["d1"]},
            r"\['d1'\] are both test and val groups",
        ),
        ({"group_by": [["var", "shared"]]}, r"group_by names obs columns, got \[var, shared\]"),
        ({"shared": ["obsm", "x"]}, r"shared is an obs mask, got \[obsm, x\]"),
    ],
)
def test_impossible_splits_are_refused(adata, params, message):
    with pytest.raises(PlanError, match=message):
        add_split_labels(adata, out=["obs", "split"], **params)


def test_a_materialized_copy_in_memory_is_writeable(adata):
    add_materialized(adata, use=("layers", None), out=["layers", "m"], form="annchain:scipy-csr")
    adata.layers["m"].data *= 2
    np.testing.assert_array_equal(adata.layers["m"].toarray(), adata.X.toarray() * 2)


@pytest.mark.parametrize(
    ("step", "params", "message"),
    [
        (
            "anndata:add_materialized",
            {"use": ("layers", None), "out": ["layers"], "form": "annchain:scipy-csr"},
            r"out is one field",
        ),
        ("anndata:add_pca", {"use": ("layers", None), "out": ["layers", "p"]}, r"out is an obsm field"),
        ("anndata:add_pca", {"use": ("layers", None), "out": []}, r"out is one field"),
        ("anndata:add_pca", {"use": ["obsm", "e"], "out": ["obsm", "p"]}, r"use is X or a layer"),
        ("anndata:add_pca", {"use": ("layers", None), "out": ["obsm", "p"], "n_comps": 0}, r"n_comps is positive"),
        ("anndata:add_zscore", {"use": ("layers", None), "out": ("layers", None)}, r"not X"),
        ("anndata:add_zscore", {"use": ("layers", None), "out": ["obs", "z"]}, r"out is a layers or obsm field"),
        ("anndata:add_zscore", {"use": ("layers", None), "out": ["varm", "z"]}, r"out is a layers or obsm field"),
        ("anndata:add_whitening", {"use": ("layers", None), "out": ["obsp", "w"]}, r"out is a layers or obsm field"),
        ("anndata:add_split_labels", {"out": ["var", "s"]}, r"out is an obs field"),
        ("anndata:add_normalized", {"use": ("layers", None), "out": ["obs", "n"]}, r"out in obs needs use in obs"),
        ("anndata:add_zscore", {"use": ["obsm", "p"], "out": ["layers", "z"]}, r"out in layers needs use in layers"),
        ("anndata:add_whitening", {"use": ["obsm", "p"], "out": ["layers", "w"]}, r"out in layers needs use in layers"),
        (
            "anndata:add_materialized",
            {"use": ["obsm", "p"], "out": ["layers", "m"], "form": "annchain:numpy"},
            r"out in layers needs use in layers",
        ),
    ],
)
def test_a_parameter_naming_one_field_is_checked(adata, step, params, message):
    with pytest.raises(ValueError, match=message):
        bind(step, params)


def test_a_wide_obs_is_read_whole_without_fragmenting(adata):
    wide = pd.DataFrame({f"c{i}": np.full(adata.n_obs, i) for i in range(120)}, index=adata.obs_names)
    adata.obs = pd.concat([adata.obs, wide], axis=1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", pd.errors.PerformanceWarning)
        assert materialize(adata).obs.shape[1] == adata.obs.shape[1]
    assert len(record) == 0


@pytest.mark.parametrize("method", ["zca", "pca", "cholesky"])
def test_whitening_regularizes_a_constant_column(adata, method):
    adata.X = adata.X.toarray()
    adata.X[:, 0] = 1
    add_whitening(adata, use=("layers", None), out=["layers", "w"], method=method)
    assert np.isfinite(adata.layers["w"]).all()
    add_whitening(adata, use=("layers", None), out=["layers", "w2"], method=method, epsilon=1.0)
    assert not np.allclose(adata.layers["w"], adata.layers["w2"])


def test_named_groups_of_one_column_match_by_value(adata):
    adata.obs["donor"] = np.repeat(np.arange(11), 20)
    add_split_labels(adata, group_by=[["obs", "donor"]], test=[1], val=[2.0], out=["obs", "split"])
    assert adata.obs.groupby("split", observed=True)["donor"].unique().map(list).to_dict() == {
        "train": [0, *range(3, 11)],
        "val": [2],
        "test": [1],
    }


def test_shared_rows_are_a_boolean_mask(adata):
    adata.obs["dose"] = np.repeat(np.arange(11), 20)
    with pytest.raises(TypeError, match=r"\[obs, dose\] is a mask, so boolean"):
        add_split_labels(adata, group_by=[["obs", "drug"]], shared=["obs", "dose"], out=["obs", "split"])
    adata.obs["first"] = adata.obs["dose"] == 0
    add_split_labels(adata, group_by=[["obs", "drug"]], shared=["obs", "first"], out=["obs", "split"])
    assert (adata.obs["split"] == "all").to_numpy().nonzero()[0].tolist() == list(range(20))


def test_a_copy_in_memory_keeps_every_form_its_input_may_have():
    produces, f = in_memory("adata", "copy"), ("layers", "n")
    both = {"adata": {f: ("annchain:scipy-csr", "annchain:dask-numpy")}}
    assert produces({}, both) == {"copy": {f: ("annchain:scipy-csr", "annchain:numpy")}}
    assert produces({}, {"adata": {f: ("annchain:scipy-csr", "other:form")}}) == {"copy": {}}  # unknown at check
