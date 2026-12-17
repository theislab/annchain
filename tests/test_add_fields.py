import anndata as ad
import numpy as np
import pandas as pd
import pytest
from annchain import InputPaths, get_step
from fast_array_utils import types as fau

from annchain_anndata import add_fields
from annchain_anndata import load as load_step

MODES = pytest.mark.parametrize("mode", ["memory", "lazy", "backed"])


def reloaded(tmp_path, adata: ad.AnnData, field: list, mode: str) -> ad.AnnData:
    """``adata`` written to zarr and loaded again, ``field`` in memory, lazy or backed."""
    adata.write_zarr(path := tmp_path / "other.zarr")
    return load_step(InputPaths(path), **({} if mode == "memory" else {mode: [field]}))


def with_state(names: pd.Index) -> ad.AnnData:
    rng = np.random.default_rng(0)
    return ad.AnnData(
        obs=pd.DataFrame({"phase": pd.Categorical(rng.choice(["G1", "S"], len(names)))}, index=names),
        obsm={"X_state": rng.random((len(names), 3), dtype=np.float32)},
    )


STATE = [["obsm", "X_state"], ["obs", "phase"]]


@pytest.mark.parametrize(  # a backed array in other rows is refused, below
    ("mode", "order"),
    [("memory", "same"), ("lazy", "same"), ("backed", "same"), ("memory", "other"), ("lazy", "other")],
)
def test_cells_get_other_adatas_fields_by_name(tmp_path, adata, reads, mode, order):
    names = adata.obs_names if order == "same" else pd.Index(["extra", *adata.obs_names[::-1]])
    state = with_state(names)
    other = reloaded(tmp_path, state, ["obsm", "X_state"], mode)
    reads.clear()
    add_fields(adata, other, fields=STATE, out=STATE)
    got = adata.obsm["X_state"]
    if order == "same":
        assert reads == []  # shared as it is: nothing read
        assert isinstance(got, fau.ZarrArray) == (mode == "backed")
    if mode == "lazy":
        assert isinstance(got, fau.DaskArray)
    rows = state.obs_names.get_indexer(adata.obs_names)
    np.testing.assert_array_equal(np.asarray(got), state.obsm["X_state"][rows])
    assert adata.obs["phase"].dtype == "category"
    assert adata.obs["phase"].tolist() == state.obs["phase"].iloc[rows].tolist()


@pytest.mark.parametrize("extra", [["extra"], []], ids=["one more row", "another order"])
def test_a_backed_array_in_other_rows_is_refused(tmp_path, adata, extra):
    names = pd.Index([*adata.obs_names, *extra]) if extra else adata.obs_names[::-1]
    other = reloaded(tmp_path, with_state(names), ["obsm", "X_state"], "backed")
    with pytest.raises(TypeError, match="other rows than the target, or another order; load it lazy"):
        add_fields(adata, other, fields=STATE, out=STATE)


def test_a_dataframe_in_obsm_goes_by_name(adata):
    names = pd.Index([f"c{i}" for i in range(6)])
    table = ad.AnnData(obs=pd.DataFrame(index=names))
    table.obsm["meta"] = pd.DataFrame({"a": np.arange(6, dtype=float), "b": 1.0}, index=names)
    cells = adata[:5].copy()
    cells.obs_names = list(names[:5])
    cells = cells[::-1].copy()
    add_fields(cells, table, fields=[["obsm", "meta"]], out=[["obsm", "meta"]])
    assert cells.obsm["meta"].index.tolist() == cells.obs_names.tolist()
    assert cells.obsm["meta"]["a"].tolist() == [4.0, 3.0, 2.0, 1.0, 0.0]


def test_features_get_a_gene_tables_column_by_var_name(adata):
    genes = list(adata.var_names[::-1]) + ["m99"]
    table = ad.AnnData(obs=pd.DataFrame({"ensembl": [f"ENSG{g}" for g in genes]}, index=genes))
    add_fields(adata, table, fields=[["obs", "ensembl"]], out=[["var", "gene_id"]])
    assert adata.var["gene_id"].tolist() == [f"ENSG{g}" for g in adata.var_names]
    with pytest.raises(KeyError, match=r"no row for \['m5'\]"):
        add_fields(adata, table[1:].copy(), fields=[["obs", "ensembl"]], out=[["var", "other"]])


def test_other_adata_with_a_repeated_name_is_refused(adata):
    with pytest.warns(UserWarning, match="not unique"), pytest.raises(ValueError, match="repeated"):
        add_fields(adata, with_state(pd.Index(["c0"] * adata.n_obs)), fields=STATE, out=STATE)


BOUND = {
    "out of another length": ({"fields": [["obsm", "a"]], "out": []}, "one field for each"),
    "the same out twice": (
        {"fields": [["obsm", "a"], ["obsm", "b"]], "out": [["obsm", "x"], ["obsm", "x"]]},
        "each field once",
    ),
    "a column into obsm": ({"fields": [["obs", "a"]], "out": [["obsm", "a"]]}, "obs column goes to"),
    "an array into a column": ({"fields": [["obsm", "a"]], "out": [["var", "a"]]}, "obs column goes to"),
    "a table into uns": ({"fields": [["obsm", "a"]], "out": [["uns", "a"]]}, "out is one field of"),
}


@pytest.mark.parametrize(("params", "message"), BOUND.values(), ids=BOUND)
def test_a_bad_parameter_is_refused_when_bound(params, message):
    with pytest.raises(ValueError, match=message):
        get_step("anndata:add_fields").bind(params)


def test_the_step_declares_what_it_reads_and_writes():
    bound = get_step("anndata:add_fields").bind({"fields": [["obsm", "emb"]], "out": [["varm", "emb"]]})
    assert bound["reads"] == {"adata": [], "other_adata": [["obsm", "emb"]]}
    assert bound["writes"] == {"adata": [["varm", "emb"]]}
