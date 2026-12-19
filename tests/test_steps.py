import numpy as np
import pandas as pd
import pytest
from annchain_core import InputPaths, get_step
from anndata.acc import A
from plans import run_step

from annchain import (
    add_mask,
    add_pca,
    add_split_labels,
    add_whitening,
    add_zscore,
    select,
)
from annchain import load as load_step


def test_split_labels_hold_out_whole_groups(adata):
    adata = run_step(add_mask, adata, use=["obs", "drug"], values=["control"], out=["obs", "is_control"])["adata"]
    adata = run_step(
        add_split_labels, adata, group_by=[["obs", "drug"]], shared=["obs", "is_control"], out=["obs", "split"], seed=1
    )["adata"]
    per_drug = adata.obs.groupby("drug", observed=True)["split"].agg(lambda s: set(s.astype(str)))
    assert all(len(labels) == 1 for labels in per_drug)
    assert per_drug["control"] == {"all"}
    assert sorted(label for (label,) in per_drug.drop("control")) == [
        "test",
        "test",
    ] + ["train"] * 7 + ["val"]


def test_mask_values_match_by_value(adata):
    adata.obs["dose"] = pd.array(np.repeat(np.arange(11), 20), dtype="Int64")
    adata.obs.loc["c0", "dose"] = pd.NA
    adata = run_step(add_mask, adata, use=["obs", "dose"], values=[0.0], out=["obs", "m"])["adata"]
    assert adata.obs["m"].to_numpy().nonzero()[0].tolist() == list(range(1, 20))


def test_split_fractions_without_groups_label_each_cell(adata):
    adata = run_step(add_split_labels, adata, out=["obs", "split"], test_frac=0.3, val_frac=0.2, seed=0)["adata"]
    counts = adata.obs["split"].value_counts()
    assert counts["all"] == counts["none"] == 0
    assert abs(counts["test"] - 66) < 20 and abs(counts["val"] - 44) < 20 and counts.sum() == 220


def test_split_fractions_round_to_the_nearest_group(adata):
    groups = col(adata, "obs", "g", [f"g{i % 100}" for i in range(adata.n_obs)])
    groups = run_step(
        add_split_labels, groups, group_by=[["obs", "g"]], test_frac=0.29, val_frac=0.1, out=["obs", "s"]
    )["adata"]
    assert groups.obs.groupby("s", observed=True)["g"].nunique().to_dict() == {"train": 61, "val": 10, "test": 29}
    with pytest.raises(ValueError, match="too few"):
        run_step(
            add_split_labels,
            groups[:3].copy(),
            group_by=[["obs", "g"]],
            test_frac=0.5,
            val_frac=0.49,
            out=["obs", "s2"],
        )["adata"]


BOUND = {
    "a field as a number": ("anndata:add_pca", {"use": 3, "out": ["obsm", "p"]}, TypeError, "fields are JSON lists"),
    "a field of no slot": (
        "anndata:add_pca",
        {"use": ["foo", "x"], "out": ["obsm", "p"]},
        ValueError,
        "not an AnnData field",
    ),
    "a reference to a column": (
        "anndata:add_pca",
        {"use": A.obsm["p"][:, 0], "out": ["obsm", "p"]},
        ValueError,
        "not an AnnData",
    ),
    "a nested uns key": ("anndata:load", {"fields": [A.uns["a"]["b"]]}, ValueError, "not an AnnData"),
    "out of materialized not one field": (
        "anndata:add_materialized",
        {"use": ["layers", None], "out": ["layers"]},
        ValueError,
        "out is one field",
    ),
    "a materialized column": (
        "anndata:add_materialized",
        {"use": ["obs", "a"], "out": ["obs", "m"]},
        ValueError,
        "use is one field of obsm or varm or obsp or varp or layers",
    ),
    "a materialized layer of obsm": (
        "anndata:add_materialized",
        {"use": ["obsm", "p"], "out": ["layers", "m"]},
        ValueError,
        "out in layers needs use in layers",
    ),
    "pca out in layers": (
        "anndata:add_pca",
        {"use": ["layers", None], "out": ["layers", "p"]},
        ValueError,
        "out is one field of obsm,",
    ),
    "pca out not one field": (
        "anndata:add_pca",
        {"use": ["layers", None], "out": []},
        ValueError,
        r"not an AnnData field: \[\]",
    ),
    "pca of obsm": (
        "anndata:add_pca",
        {"use": ["obsm", "e"], "out": ["obsm", "p"]},
        ValueError,
        "use is one field of layers,",
    ),
    "no components": (
        "anndata:add_pca",
        {"use": ["layers", None], "out": ["obsm", "p"], "n_comps": 0},
        ValueError,
        "n_comps is a positive integer",
    ),
    "no rows a block": (
        "anndata:add_mask",
        {"use": ["layers", None], "out": ["obs", "m"], "block_rows": 0},
        ValueError,
        "block_rows is a positive integer, got 0",
    ),
    "a budget without units": (
        "anndata:sort",
        {"by": [["obs", "a"]], "budget": "256"},
        ValueError,
        "budget is a size with units, such as '256 MiB', got '256'",
    ),
    "a budget of no bytes": ("anndata:sort", {"by": [["obs", "a"]], "budget": "0 MiB"}, ValueError, "budget is a size"),
    "a budget in metres": ("anndata:sort", {"by": [["obs", "a"]], "budget": "3 m"}, ValueError, "budget is a size"),
    "a mask of the other axis": (
        "anndata:add_pca",
        {"use": ["layers", None], "out": ["obsm", "p"], "mask_obs": ["var", "shared"]},
        ValueError,
        r"mask_obs is one field of obs, \[slot, key\]; got \['var', 'shared'\]",
    ),
    "zscore into X": ("anndata:add_zscore", {"use": ["layers", None], "out": ["layers", None]}, ValueError, "not X"),
    "zscore into obs": (
        "anndata:add_zscore",
        {"use": ["layers", None], "out": ["obs", "z"]},
        ValueError,
        "out is one field of layers or obsm",
    ),
    "zscore into varm": (
        "anndata:add_zscore",
        {"use": ["layers", None], "out": ["varm", "z"]},
        ValueError,
        "out is one field of layers or obsm",
    ),
    "zscore of obsm into layers": (
        "anndata:add_zscore",
        {"use": ["obsm", "p"], "out": ["layers", "z"]},
        ValueError,
        "out in layers needs use in layers",
    ),
    "whitening into obsp": (
        "anndata:add_whitening",
        {"use": ["layers", None], "out": ["obsp", "w"]},
        ValueError,
        "layers or obsm",
    ),
    "whitening of obsm into layers": (
        "anndata:add_whitening",
        {"use": ["obsm", "p"], "out": ["layers", "w"]},
        ValueError,
        "out in layers needs use in layers",
    ),
    "an unknown whitening": (
        "anndata:add_whitening",
        {"use": ["layers", None], "out": ["layers", "w"], "method": "svd"},
        ValueError,
        "method is zca, pca or cholesky, not 'svd'",
    ),
    "normalized obs of a layer": (
        "anndata:add_normalized",
        {"use": ["layers", None], "out": ["obs", "n"]},
        ValueError,
        "out in obs needs use in obs",
    ),
    "mask values as a string": (
        "anndata:add_mask",
        {"use": ["obs", "drug"], "values": "d0", "out": ["obs", "m"]},
        TypeError,
        r"values is a list of values, e.g. \['d0'\]",
    ),
    "a mask from obs into var": (
        "anndata:add_mask",
        {"use": ["obs", "drug"], "values": ["d0"], "out": ["var", "m"]},
        ValueError,
        r"out is one field of obs, \[slot, key\]; got \['var', 'm'\]",
    ),
    "split labels in var": ("anndata:add_split_labels", {"out": ["var", "s"]}, ValueError, "out is one field of obs,"),
    "split fractions over one": (
        "anndata:add_split_labels",
        {"out": ["obs", "s"], "test_frac": 0.7, "val_frac": 0.5},
        ValueError,
        "nothing to train on",
    ),
    "a negative fraction": (
        "anndata:add_split_labels",
        {"out": ["obs", "s"], "test_frac": -0.1},
        ValueError,
        r"fractions are between 0 and 1: test_frac=-0.1, val_frac=0.1",
    ),
    "fractions over one beside named groups": (
        "anndata:add_split_labels",
        {"out": ["obs", "s"], "group_by": [["obs", "drug"]], "test": ["d0"], "test_frac": 1.4, "val_frac": 8.0},
        ValueError,
        r"fractions are between 0 and 1: test_frac=1.4, val_frac=8.0",
    ),
    "a group both test and val": (
        "anndata:add_split_labels",
        {"out": ["obs", "s"], "group_by": [["obs", "drug"]], "test": ["d0", "d1"], "val": ["d1"]},
        ValueError,
        r"\['d1'\] are both test and val groups",
    ),
    "test groups without group_by": (
        "anndata:add_split_labels",
        {"out": ["obs", "s"], "test": ["d0"]},
        ValueError,
        "test and val name groups; give group_by",
    ),
    "group_by in var": (
        "anndata:add_split_labels",
        {"out": ["obs", "s"], "group_by": [["var", "shared"]]},
        ValueError,
        r"group_by names obs columns, got \[var, shared\]",
    ),
    "shared in obsm": (
        "anndata:add_split_labels",
        {"out": ["obs", "s"], "shared": ["obsm", "x"]},
        ValueError,
        r"shared is one field of obs, \[slot, key\]; got \['obsm', 'x'\]",
    ),
    "a lazy column": (
        "anndata:load",
        {"fields": [["obs", "picked"]], "lazy": [["obs", "picked"]]},
        ValueError,
        r"lazy names \['\[obs, picked\]'\]; only arrays",
    ),
    "a select mask of no column": ("anndata:select", {"mask": ["obs"]}, ValueError, "mask is one field"),
    "select names as a string": ("anndata:select", {"names": "m0"}, TypeError, r"names is a list of names, e.g."),
    "select along another axis": ("anndata:select", {"axis": "x"}, ValueError, "axis is obs or var, not 'x'"),
    "select by names and mask": (
        "anndata:select",
        {"names": ["c0"], "mask": ["obs", "m"]},
        TypeError,
        "give names or mask, not both",
    ),
    "a select mask of the other axis": (
        "anndata:select",
        {"mask": ["var", "m"]},
        ValueError,
        r"mask is one field of obs, \[slot, key\]; got \['var', 'm'\]",
    ),
    "sort by nothing": ("anndata:sort", {"by": []}, ValueError, r"by names columns, such as \[\[obs, batch\]\]"),
    "sort by a whole frame": ("anndata:sort", {"by": [["obs"]]}, ValueError, r"by names columns, such as"),
    "sort by both axes": ("anndata:sort", {"by": [["obs", "g"], ["var", "v"]]}, ValueError, "of one axis, obs or var"),
    "sort by obsm": ("anndata:sort", {"by": [["obsm", "g"]]}, ValueError, "by names columns of one axis, obs or var"),
    "sort by a mask of the other axis": (
        "anndata:sort",
        {"by": [["obs", "g"]], "mask": ["var", "keep"]},
        ValueError,
        "mask is one field of obs",
    ),
    "sort features into a target": (
        "anndata:sort",
        {"by": [["var", "v"]], "target": "s.zarr"},
        ValueError,
        "a sort into a target orders cells",
    ),
    "sort into an h5ad": ("anndata:sort", {"by": [["obs", "g"]], "target": "s.h5ad"}, ValueError, "zarr store, not"),
    "non-zero mask of varm into obs": (
        "anndata:add_mask",
        {"use": ["varm", "p"], "out": ["obs", "e"]},
        ValueError,
        "use is one field of",
    ),
    "non-zero mask of obsm into var": (
        "anndata:add_mask",
        {"use": ["obsm", "p"], "out": ["var", "e"]},
        ValueError,
        "use is one field of",
    ),
    "non-zero mask into a layer": (
        "anndata:add_mask",
        {"use": ["layers", None], "out": ["layers", "e"]},
        ValueError,
        "out is one",
    ),
    "a left join": ("anndata:concat", {"join": "left"}, ValueError, "join is inner or outer"),
}


@pytest.mark.parametrize(("step", "params", "error", "message"), BOUND.values(), ids=BOUND)
def test_a_parameter_is_checked_when_bound(step, params, error, message):
    with pytest.raises(error, match=message):
        get_step(step).bind(params)


@pytest.mark.parametrize(
    ("ref", "field"),
    [
        (A.X, ["layers", None]),
        (A.layers["k"], ["layers", "k"]),
        (A.obsm["k"], ["obsm", "k"]),
        (A.obs["c"], ["obs", "c"]),
        (A.uns["k"], ["uns", "k"]),
        (A.obsm, ["obsm"]),
        (A.obs, ["obs"]),
    ],
)
def test_an_anndata_acc_reference_is_bound_as_its_field(ref, field):
    assert get_step("anndata:load").bind({"fields": [ref]})["params"]["fields"] == [field]


def test_a_step_called_with_references_writes_what_it_does_with_fields(adata):
    adata = run_step(add_mask, adata, use=["obs", "drug"], values=["control"], out=["obs", "by_list"])["adata"]
    adata = run_step(add_mask, adata, use=A.obs["drug"], values=["control"], out=A.obs["by_ref"])["adata"]
    assert adata.obs["by_ref"].any() and (adata.obs["by_ref"] == adata.obs["by_list"]).all()


MODES = pytest.mark.parametrize(
    "mode", [{}, {"lazy": [["layers", None]]}, {"backed": [["layers", None]]}], ids=["memory", "lazy", "backed"]
)


@MODES
@pytest.mark.parametrize("axis", ["obs", "var"])
def test_nonzero_mask_marks_rows_and_columns_with_an_entry(tmp_path, make_tissue, reads, mode, axis):
    adata = make_tissue(60)
    x = adata.X.tolil()
    x[3, :] = 0
    x[3, :2] = [1, -1]  # sums to zero, still expressed
    x[5, :] = 0
    x[5, 0] = 1
    x[:, 6:] = 0
    x[50, 6] = 2  # the column's only entry, past the first block
    x = x.tocsr()
    x.data[x.indptr[5] : x.indptr[6]] = 0  # a stored zero, not an entry
    adata.X = x
    adata.write_zarr(tmp_path / "t.zarr")
    expected = np.asarray(abs(x).sum(axis=1 if axis == "obs" else 0)).ravel() > 0
    if axis == "obs":
        assert expected[3] and not expected[5]
    else:
        assert expected[6] and not expected[7]
    got = run_step(load_step, InputPaths(tmp_path / "t.zarr"), fields=[["layers", None]], **mode)["adata"]
    reads.clear()
    got = run_step(add_mask, got, use=["layers", None], out=[axis, "expressed"], block_rows=7)[
        "adata"
    ]  # many blocks of rows, the last one short
    if "backed" in mode:  # a block at a time, never all of it
        assert 0 < max(n for p, n in reads if p in ("X/data", "X/indices")) < x.nnz
    assert getattr(got, axis)["expressed"].dtype == bool
    np.testing.assert_array_equal(getattr(got, axis)["expressed"], expected)


@MODES
def test_nonzero_mask_of_no_rows(tmp_path, make_tissue, mode):
    make_tissue()[:0].copy().write_zarr(tmp_path / "t.zarr")
    adata = run_step(load_step, InputPaths(tmp_path / "t.zarr"), fields=[["layers", None]], **mode)["adata"]
    adata = run_step(add_mask, adata, use=["layers", None], out=["obs", "expressed"])["adata"]
    assert adata.obs["expressed"].shape == (0,)


def test_nonzero_mask_of_varm_marks_features(make_tissue):
    adata = make_tissue()
    pca = np.ones((adata.n_vars, 3))
    pca[2] = 0
    adata.varm["pca"] = pca
    adata = run_step(add_mask, adata, use=["varm", "pca"], out=["var", "loaded"])["adata"]
    np.testing.assert_array_equal(adata.var["loaded"], np.arange(adata.n_vars) != 2)


def col(adata, axis, name, values):
    getattr(adata, axis)[name] = values
    return adata


def first(adata, n):
    return col(adata, "obs", "first", np.arange(adata.n_obs) < n)


def with_raw(adata):
    adata.raw = adata
    return adata


TWO_ROWS = r"mask_obs \['obs', 'first'\] selects 1 rows; a fit needs at least 2"

WRONG_DATA = {
    "pca of no columns": (
        lambda a: run_step(
            add_pca, col(a, "var", "none", False), use=["layers", None], mask_var=["var", "none"], out=["obsm", "pca"]
        )["adata"],
        ValueError,
        r"mask_var \['var', 'none'\] selects no columns",
    ),
    "pca of one row": (
        lambda a: run_step(add_pca, first(a, 1), use=["layers", None], mask_obs=["obs", "first"], out=["obsm", "f"])[
            "adata"
        ],
        ValueError,
        TWO_ROWS,
    ),
    "zscore of one row": (
        lambda a: run_step(add_zscore, first(a, 1), use=["layers", None], mask_obs=["obs", "first"], out=["obsm", "f"])[
            "adata"
        ],
        ValueError,
        TWO_ROWS,
    ),
    "whitening of one row": (
        lambda a: run_step(
            add_whitening, first(a, 1), use=["layers", None], mask_obs=["obs", "first"], out=["obsm", "f"]
        )["adata"],
        ValueError,
        TWO_ROWS,
    ),
    "a mask value of another type": (
        lambda a: run_step(
            add_mask,
            col(a, "obs", "dose", np.repeat(np.arange(11), 20)),
            use=["obs", "dose"],
            values=["0"],
            out=["obs", "m"],
        )["adata"],
        ValueError,
        r"has no value \['0'\]",
    ),
    "a test group that is not there": (
        lambda a: run_step(add_split_labels, a, group_by=[["obs", "drug"]], test=["d99"], out=["obs", "s"])["adata"],
        ValueError,
        r"\['d99'\] are not groups",
    ),
    "shared rows not boolean": (
        lambda a: run_step(
            add_split_labels,
            col(a, "obs", "dose", np.repeat(np.arange(11), 20)),
            group_by=[["obs", "drug"]],
            shared=["obs", "dose"],
            out=["obs", "s"],
        )["adata"],
        TypeError,
        r"\[obs, dose\] is a mask, so boolean",
    ),
    "select names not there": (
        lambda a: run_step(select, a, names=["c0", "x"])["selected"],
        KeyError,
        r"1 obs names are not there",
    ),
    "select names repeated": (
        lambda a: run_step(select, a, names=["c0", "c0"])["selected"],
        ValueError,
        "names repeat",
    ),
    "select nothing": (
        lambda a: run_step(select, first(a, 0), mask=["obs", "first"])["selected"],
        ValueError,
        "nothing selected along obs",
    ),
    "rename one not there": (
        lambda a: run_step(select, a, axis="var", rename={"x": "y"})["selected"],
        KeyError,
        r"rename names \['x'\], which are not var names",
    ),
    "select an old name after renaming it": (
        lambda a: run_step(select, a, axis="var", names=["m0"], rename={"m0": "CD41"})["selected"],
        KeyError,
        r"1 var names are not there, e.g. \['m0'\]",
    ),
    "rename into a repeat": (
        lambda a: run_step(select, a, axis="var", names=["m2"], rename={"m0": "m1"})["selected"],
        ValueError,
        r"rename makes var names repeat: \['m1'\]",
    ),
    "a whole object with raw": (
        lambda a: run_step(select, with_raw(a), names=["c0"])["selected"],
        ValueError,
        "AnnData.raw",
    ),
}


@pytest.mark.parametrize(("do", "error", "message"), WRONG_DATA.values(), ids=WRONG_DATA)
def test_data_a_step_cannot_use_is_refused(adata, do, error, message):
    with pytest.raises(error, match=message):
        do(adata)


def test_a_wide_obs_is_read_whole_without_fragmenting(adata):
    wide = pd.DataFrame({f"c{i}": np.full(adata.n_obs, i) for i in range(120)}, index=adata.obs_names)
    adata.obs = pd.concat([adata.obs, wide], axis=1)
    assert (
        run_step(select, adata)["selected"].obs.shape[1] == adata.obs.shape[1]
    )  # a fragmented frame warns, which fails the test


@pytest.mark.parametrize("method", ["zca", "pca", "cholesky"])
def test_whitening_regularizes_a_constant_column(adata, method):
    adata.X = adata.X.toarray()
    adata.X[:, 0] = 1
    adata = run_step(add_whitening, adata, use=("layers", None), out=["layers", "w"], method=method)["adata"]
    assert np.isfinite(adata.layers["w"]).all()
    adata = run_step(add_whitening, adata, use=("layers", None), out=["layers", "w2"], method=method, epsilon=1.0)[
        "adata"
    ]
    assert not np.allclose(adata.layers["w"], adata.layers["w2"])


def test_named_groups_of_one_column_match_by_value(adata):
    adata.obs["donor"] = np.repeat(np.arange(11), 20)
    adata = run_step(add_split_labels, adata, group_by=[["obs", "donor"]], test=[1], val=[2.0], out=["obs", "split"])[
        "adata"
    ]
    assert adata.obs.groupby("split", observed=True)["donor"].unique().map(list).to_dict() == {
        "train": [0, *range(3, 11)],
        "val": [2],
        "test": [1],
    }


def test_shared_rows_are_labelled_all(adata):
    adata = run_step(
        add_split_labels, first(adata, 20), group_by=[["obs", "drug"]], shared=["obs", "first"], out=["obs", "split"]
    )["adata"]
    assert (adata.obs["split"] == "all").to_numpy().nonzero()[0].tolist() == list(range(20))
