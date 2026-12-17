import numpy as np
import pandas as pd
import pytest
from annchain import get_step

from annchain_anndata import add_one_hot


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


@pytest.mark.parametrize("value", ["d1/d2", "", 5], ids=["a slash", "empty", "a number"])
def test_one_hot_refuses_values_that_are_not_uns_keys(adata, value):
    adata.obs["drug"] = adata.obs["drug"].replace({"d1": value})
    with pytest.raises(ValueError, match="not uns keys"):
        add_one_hot(adata, use=["obs", "drug"], out=["uns", "drug"])


@pytest.mark.parametrize(
    ("params", "error", "message"),
    [
        ({"categories": "abc"}, TypeError, "a list"),
        ({"categories": ["a/b"]}, ValueError, "not uns keys"),
        ({"categories": [1, 2]}, ValueError, "not uns keys"),
        ({"categories": ["a", "a"]}, ValueError, "each value once"),
        ({"use": ["obsm", "d"]}, ValueError, "use is one"),
        ({"out": ["obsm", "d"]}, ValueError, "out is one"),
    ],
    ids=["categories as a string", "a slash", "numbers", "a repeated category", "an array", "out outside uns"],
)
def test_one_hot_parameters_are_checked_when_bound(params, error, message):
    with pytest.raises(error, match=message):
        get_step("anndata:add_one_hot").bind({"use": ["obs", "d"], "out": ["uns", "d"]} | params)
