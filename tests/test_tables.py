import anndata as ad
import numpy as np
import pandas as pd
import pytest
from annchain import InputPaths, Plan, PlanError, get_step

from annchain_anndata import add_one_hot, load_table


@pytest.fixture
def frame() -> pd.DataFrame:
    """A drug embedding as a downloaded table: ids with leading zeros, numbers, and a text column."""
    return pd.DataFrame({"drug": ["007", "1", "08"], "e0": [0.5, 1.5, 2.5], "e1": [3, 4, 5], "moa": ["x", "y", "z"]})


def written(tmp_path, frame: pd.DataFrame, suffix: str = ".csv"):
    path = tmp_path / f"drugs{suffix}"
    frame.to_csv(path, sep="\t" if suffix == ".tsv" else ",", index=False)
    return InputPaths(path)


@pytest.mark.parametrize("suffix", [".csv", ".tsv"])
def test_a_table_loads_as_an_anndata_of_entities(tmp_path, frame, suffix):
    table = load_table(written(tmp_path, frame, suffix), index="drug", columns=["e0", "e1"], key="emb")
    assert table.obs_names.tolist() == ["007", "1", "08"]  # names stay text
    assert table.n_vars == 0
    np.testing.assert_array_equal(table.obsm["emb"], [[0.5, 3], [1.5, 4], [2.5, 5]])
    assert table.obsm["emb"].dtype == np.float64


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"index": "name"}, KeyError, "no column 'name'"),
        ({"index": "drug", "columns": ["e9"]}, KeyError, r"no columns \['e9'\]"),
        ({"index": "drug"}, TypeError, r"\['moa'\] are not numbers"),
    ],
    ids=["no index column", "unknown column", "a text column"],
)
def test_a_table_read_wrongly_is_refused(tmp_path, frame, kwargs, error, message):
    with pytest.raises(error, match=message):
        load_table(written(tmp_path, frame), **kwargs)


@pytest.mark.parametrize(
    ("drug", "error", "message"),
    [
        (["007", "007", "08"], ValueError, r"\['007'\] are repeated"),
        (["007", None, "08"], ValueError, "1 rows have no"),
    ],
    ids=["a repeated name", "a missing name"],
)
def test_rows_are_named_once_each(tmp_path, frame, drug, error, message):
    frame["drug"] = drug
    with pytest.raises(error, match=message):
        load_table(written(tmp_path, frame), index="drug", columns=["e0"])


def test_booleans_are_not_numbers(tmp_path, frame):
    frame["flag"] = [True, False, True]
    with pytest.raises(TypeError, match=r"\['flag'\] are not numbers"):
        load_table(written(tmp_path, frame), index="drug", columns=["e0", "flag"])


def test_na_is_a_name_and_an_empty_table_is_refused(tmp_path, frame):
    frame["drug"] = ["NA", "None", "null"]
    assert load_table(written(tmp_path, frame), index="drug", columns=["e0"]).obs_names.tolist() == [
        "NA",
        "None",
        "null",
    ]
    with pytest.raises(ValueError, match="has no rows"):
        load_table(written(tmp_path, frame[:0]), index="drug", columns=["e0"])


def test_a_table_of_another_format_is_refused(tmp_path, frame):
    frame.to_json(path := tmp_path / "drugs.json")
    with pytest.raises(ValueError, match="not one of .csv, .tsv"):
        load_table(InputPaths(path), index="drug")


@pytest.mark.parametrize(
    ("step", "params", "error", "message"),
    [
        ("anndata:load_table", {"index": "e", "columns": "e0"}, TypeError, "a list of column names"),
        ("anndata:add_one_hot", {"use": ["obs", "d"], "out": ["uns", "d"], "categories": "abc"}, TypeError, "a list"),
        ("anndata:add_one_hot", {"use": ["obs", "d"], "out": ["uns", "d"], "categories": ["a/b"]}, ValueError, "'/'"),
    ],
    ids=["columns as a string", "categories as a string", "a category with a slash"],
)
def test_a_parameter_is_checked_when_bound(step, params, error, message):
    with pytest.raises(error, match=message):
        get_step(step).bind(params)


def gene_table_plan(tmp_path, base, fields: list) -> Plan:
    """A gene table loaded from a CSV, one row per marker and one more, added to the cells' var by name."""
    genes = [f"m{i}" for i in (5, 3, 1, 0, 2, 4, 9)]
    table = written(tmp_path, pd.DataFrame({"gene": genes, "e0": np.arange(7.0), "e1": 1.0}))
    steps = [
        {"step": "anndata:load_table", "inputs": {"source": "drugs"}, "index": "gene", "key": "emb"},
        {"step": "anndata:load", "inputs": {"source": "cells"}, "fields": [["obs", "drug"]]},
        {
            "step": "anndata:add_fields",
            "inputs": {"adata": "adata", "other_adata": "table"},
            "fields": fields,
            "out": [["varm", "emb"]],
        },
        {
            "step": "anndata:write",
            "inputs": {"adata": "adata"},
            "target": str(tmp_path / "t.zarr"),
            "fields": [["varm", "emb"]],
        },
    ]
    return Plan.from_dict({"inputs": {"cells": str(base), "drugs": str(table.path)}, "steps": steps})


def test_a_plan_checks_what_it_reads_of_a_loaded_table(tmp_path, base):
    with pytest.raises(PlanError, match="wrong"):
        gene_table_plan(tmp_path, base, [["obsm", "wrong"]]).check()


def test_a_plan_adds_a_csv_table_to_var_by_name(tmp_path, base):
    plan = gene_table_plan(tmp_path, base, [["obsm", "emb"]])
    plan.check()
    plan.run()
    got = ad.read_zarr(tmp_path / "t.zarr").varm["emb"]
    np.testing.assert_array_equal(got[:, 0], [3.0, 2.0, 4.0, 1.0, 5.0, 0.0])  # m0..m5, in var order


def test_one_hot_without_categories_codes_the_values_present_sorted(adata):
    adata.obs["drug"] = adata.obs["drug"].where(adata.obs["drug"] != "d5")  # missing values are no category
    add_one_hot(adata, use=["obs", "drug"], out=["uns", "drug"])
    table = adata.uns["drug"]
    names = sorted(set(adata.obs["drug"].dropna()))
    assert list(table) == names
    np.testing.assert_array_equal(np.stack([table[n] for n in names]), np.eye(len(names), dtype=np.float32))


def test_one_hot_of_a_categorical_column_codes_only_the_values_present(adata):
    adata.obs["drug"] = pd.Categorical(adata.obs["drug"], categories=[*adata.obs["drug"].unique(), "unused"])
    add_one_hot(adata, use=["obs", "drug"], out=["uns", "drug"])
    assert list(adata.uns["drug"]) == sorted(set(adata.obs["drug"]))


def test_one_hot_with_categories_keeps_their_order_and_codes_each(adata):
    categories = ["control", *[f"d{i}" for i in range(9, -1, -1)], "d99"]
    add_one_hot(adata, use=["obs", "drug"], out=["uns", "drug"], categories=categories)
    table = adata.uns["drug"]
    assert list(table) == categories  # d99, in no cell, too: every store coded with this list gets this table
    np.testing.assert_array_equal(table["d9"], np.eye(len(categories), dtype=np.float32)[1])


def test_one_hot_refuses_a_value_outside_its_categories(adata):
    with pytest.raises(ValueError, match=r"\['d9'\] that are not in categories"):
        add_one_hot(
            adata, use=["obs", "drug"], out=["uns", "drug"], categories=["control", *[f"d{i}" for i in range(9)]]
        )


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"use": ["obs", "d"], "out": ["uns", "d"], "categories": ["a", "a"]}, "each value once"),
        ({"use": ["obsm", "d"], "out": ["uns", "d"]}, "use is one"),
        ({"use": ["obs", "d"], "out": ["obsm", "d"]}, "out is one"),
    ],
    ids=["a repeated category", "an array", "out outside uns"],
)
def test_one_hot_parameters_are_checked_when_bound(params, message):
    with pytest.raises(ValueError, match=message):
        get_step("anndata:add_one_hot").bind(params)
