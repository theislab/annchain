import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from annchain import ANY, PlanError, implementation, step
from annchain.types import SCIPY_CSR

from annchain_anndata import X, add_materialized, add_split_labels, concat, materialize, select, sort


def test_split_labels_hold_out_whole_groups(adata):
    add_split_labels(
        adata,
        group_by=["drug"],
        shared={"drug": "control"},
        out=["obs", "split"],
        seed=1,
    )
    per_drug = adata.obs.groupby("drug", observed=True)["split"].agg(lambda s: set(s.astype(str)))
    assert all(len(labels) == 1 for labels in per_drug)
    assert per_drug["control"] == {"all"}
    assert sorted(label for (label,) in per_drug.drop("control")) == [
        "test",
        "test",
    ] + ["train"] * 7 + ["val"]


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
    assert materialize(adata).n_obs == adata.n_obs


def test_a_mask_selects_by_position_when_names_repeat(adata):
    adata.obs_names = ["c"] * adata.n_obs
    adata.obs["first"] = np.arange(adata.n_obs) < 3
    assert select(adata, mask=["obs", "first"]).n_obs == 3


def test_a_mask_of_the_other_axis_is_refused(adata):
    from annchain import PlanError

    from annchain_anndata import add_pca

    with pytest.raises(PlanError, match="mask_obs is a obs field"):
        add_pca(adata, use=X, out=["obsm", "pca"], mask_obs=["var", "shared"])


def test_a_step_cannot_change_what_it_read(adata):
    @step("tests:scale_in_place", reads={"adata": [X]})
    def scale_in_place(adata: ad.AnnData): ...

    implementation(scale_in_place, name="x", accepts=ANY, produces=ANY)(lambda adata: adata.X.data.__imul__(2))
    before = adata.X.copy()
    with pytest.raises(ValueError, match="read-only"):
        scale_in_place(adata)
    assert (adata.X != before).nnz == 0


def test_split_fractions_leave_rows_to_train_on(adata):
    with pytest.raises(PlanError, match="nothing to train on"):
        add_split_labels(adata, out=["obs", "split"], test_frac=0.7, val_frac=0.5)


def test_concat_takes_a_dict_of_anndata(make):
    joined = concat({"a": make()[:30].copy(), "b": make()[30:50].copy()}, label="donor", index_unique="-")
    assert joined.obs["donor"].value_counts().to_dict() == {"a": 30, "b": 20}


def test_a_collection_reads_a_field_of_every_member(make):
    @step("tests:count_each", reads={"parts": [["obs", "x"]]})
    def count_each(parts: dict[str, ad.AnnData]): ...

    implementation(count_each, name="x", accepts=ANY, produces=ANY)(lambda parts: None)
    a = make()[:30].copy()
    a.obs["x"] = 1
    with pytest.raises(KeyError, match=r"\[b\] has no \['\[obs, x\]'\]"):
        count_each({"a": a, "b": make()[30:50].copy()})
    with pytest.raises(PlanError, match="'adata' is of type dict; the step takes anndata:anndata"):
        select({"a": a}, names=["c0"])


def test_a_materialized_copy_in_memory_is_writeable(adata):
    add_materialized(adata, use=X, out=["layers", "m"], form=SCIPY_CSR)
    adata.layers["m"].data *= 2
    np.testing.assert_array_equal(adata.layers["m"].toarray(), adata.X.toarray() * 2)


@pytest.mark.parametrize(
    ("step", "params", "message"),
    [
        ("anndata:select", {"mask": ["obs"]}, r"mask is one field"),
        ("anndata:add_materialized", {"use": X, "out": ["layers"], "form": SCIPY_CSR}, r"out is one field"),
        ("anndata:add_pca", {"use": X, "out": ["layers", "p"]}, r"out is an obsm field"),
        ("anndata:add_pca", {"use": X, "out": []}, r"out is one field"),
        ("anndata:add_zscore", {"use": X, "out": X}, r"not X"),
    ],
)
def test_a_parameter_naming_one_field_is_checked(adata, step, params, message):
    from annchain import declare

    with pytest.raises(ValueError, match=message):
        declare(step, params)


def test_sort_is_stable_and_checks_its_columns():
    adata = ad.AnnData(obs={"g": [2, 1, 2, 1]}, var={"v": [0]}, X=np.arange(4.0)[:, None])
    adata.obs_names = ["a", "b", "c", "d"]
    assert list(sort(adata, by="g").obs_names) == ["b", "d", "a", "c"]
    with pytest.raises(PlanError, match="by must be a column name"):
        sort(adata, by=[])


def test_a_wide_obs_is_read_whole_without_fragmenting(adata):
    wide = pd.DataFrame({f"c{i}": np.full(adata.n_obs, i) for i in range(120)}, index=adata.obs_names)
    adata.obs = pd.concat([adata.obs, wide], axis=1)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", pd.errors.PerformanceWarning)
        assert materialize(adata).obs.shape[1] == adata.obs.shape[1]
    assert len(record) == 0


def test_an_acc_reference_names_a_whole_element():
    from anndata.acc import A

    from annchain_anndata import AnnDataFields

    assert AnnDataFields().parse(A.obsm["pca"]) == ("obsm", "pca")
    with pytest.raises(ValueError, match="not an AnnData field"):
        AnnDataFields().parse(A.X[:, "g"])
