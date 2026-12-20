import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp
from annchain_core import InputPaths, Plan, get_step
from anndata.acc import A
from dask import delayed
from dask.callbacks import Callback
from plans import run_step

from annchain import (
    highly_variable_genes,
    load,
    log1p,
    normalize_total,
    pca,
    preflight,
    split_labels,
)


def fitted(adata):
    adata.obs["is_control"] = (adata.obs["drug"] == "control").to_numpy()
    adata = run_step(
        split_labels, adata, group_by=[["obs", "drug"]], shared=["obs", "is_control"], out=["obs", "split"], seed=1
    )["adata"]
    adata.obs["is_fit"] = adata.obs["split"].isin(["train", "all"]).to_numpy()
    adata = run_step(
        pca,
        adata,
        use=("layers", None),
        mask_var=["var", "shared"],
        mask_obs=["obs", "is_fit"],
        out=["obsm", "pca"],
        n_comps=3,
    )["adata"]
    return adata


def test_fitted_steps_fit_on_mask_rows_only(adata, make):
    a = fitted(adata)
    fit = a.obs["is_fit"].to_numpy()
    assert (a.varm["pca"][~a.var["shared"].to_numpy()] == 0).all()
    np.testing.assert_allclose(a.obsm["pca"][fit].mean(0), 0, atol=1e-5)

    # held-out rows changed, differently per column: nothing fitted may move
    changed = make()
    x = changed.X.toarray()
    x[~fit] = x[~fit] * np.arange(1, 7) * 10 + 100
    changed.X = x
    b = fitted(changed)
    np.testing.assert_allclose(b.uns["pca"]["mean"], a.uns["pca"]["mean"], rtol=1e-5)
    np.testing.assert_allclose(np.abs(b.varm["pca"]), np.abs(a.varm["pca"]), atol=1e-8)


def test_fitted_values(adata):
    rng = np.random.default_rng(1)
    adata.obs["fit"] = rng.random(adata.n_obs) < 0.5
    x = adata.X.toarray().astype(np.float64)
    adata = run_step(pca, adata, use=("layers", None), mask_obs=["obs", "fit"], out=["obsm", "pca"], n_comps=6)["adata"]
    rows = adata.obs["fit"].to_numpy()
    mean = x[rows].mean(0)
    np.testing.assert_allclose(adata.uns["pca"]["mean"], mean)
    np.testing.assert_allclose(adata.obsm["pca"], (x - mean) @ adata.varm["pca"], rtol=1e-4, atol=1e-4)  # centred
    np.testing.assert_allclose(adata.uns["pca"]["variance_ratio"].sum(), 1, rtol=1e-6)  # all 6 components


def test_normalized_values(adata):
    x = adata.X.toarray().astype(np.float64)
    adata = run_step(normalize_total, adata, use=("layers", None), out=["layers", "norm"], target_sum=100)["adata"]
    np.testing.assert_allclose(adata.layers["norm"].toarray(), x / x.sum(1, keepdims=True) * 100, rtol=1e-5)
    adata = run_step(log1p, adata, use=("layers", "norm"), out=["layers", "lognorm"])["adata"]
    expected = np.log1p(x / x.sum(1, keepdims=True) * 100)
    np.testing.assert_allclose(adata.layers["lognorm"].toarray(), expected, rtol=1e-5)
    adata = run_step(normalize_total, adata, use=("layers", None), out=["layers", "default"])["adata"]
    np.testing.assert_allclose(adata.layers["default"].toarray().sum(1), 1e4, rtol=1e-5)


@pytest.mark.parametrize("step", [normalize_total, log1p])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_normalized_keeps_the_sparse_format_as_float32(adata, fmt, step):
    adata.X = adata.X.asformat(fmt).astype(np.float64)
    adata = run_step(step, adata, use=("layers", None), out=["layers", "n"])["adata"]
    assert adata.layers["n"].format == fmt and adata.layers["n"].dtype == np.float32


@pytest.mark.parametrize("fmt", ["dense", "csr", "csc"])
def test_normalization_stays_lazy_and_preserves_input(adata, fmt):
    x = adata.X.toarray() if fmt == "dense" else adata.X.asformat(fmt)
    adata.X = da.from_array(x.astype(np.int32), chunks=(50, 3))
    original = adata.X.compute()
    steps = [
        {"step": normalize_total, "inputs": {"adata": "a"}, "use": A.X, "out": A.layers["norm"], "target_sum": 100},
        {"step": log1p, "inputs": {"adata": "a"}, "use": A.layers["norm"], "out": A.layers["log"]},
    ]
    with Callback(start=lambda _: pytest.fail("computed during the step")):
        result = Plan({"a": adata}, steps, returns={"a": None}).run(preflight=preflight)["a"]
    assert isinstance(result.layers["norm"], da.Array)
    logged = result.layers["log"]
    assert isinstance(logged, da.Array) and logged.dtype == np.float32
    actual = logged.compute()
    after = adata.X.compute()
    if fmt != "dense":
        assert actual.format == fmt
        actual = actual.toarray()
        original, after = original.toarray(), after.toarray()
    np.testing.assert_array_equal(after, original)
    np.testing.assert_allclose(actual, np.log1p(original / original.sum(1, keepdims=True) * 100), rtol=1e-5)


def test_lazy_log1p_leaves_duplicate_sparse_entries_untouched():
    block = sp.csr_matrix((np.array([2, 3], dtype=np.float32), [0, 0], [0, 2]), shape=(1, 1))
    block.data.flags.writeable = False
    x = da.from_delayed(delayed(block), shape=block.shape, dtype=block.dtype, meta=block)
    result = run_step(log1p, ad.AnnData(x), use=A.X, out=A.layers["log"])["adata"]
    np.testing.assert_allclose(result.layers["log"].compute().toarray(), [[np.log1p(5)]])
    np.testing.assert_array_equal(block.data, [2, 3])


@pytest.mark.parametrize("op", [normalize_total, log1p])
def test_normalization_refuses_backed_input_at_runtime(base, op):
    adata = run_step(load, InputPaths(base), backed=[A.X])["adata"]
    with pytest.raises(TypeError, match=r"use \[layers, null\] is backed"):
        run_step(op, adata, use=A.X, out=A.layers["n"])


@pytest.mark.parametrize(
    ("fmt", "mode"), [("csr", "lazy"), ("csr", "backed"), ("csc", "lazy")], ids=["csr-lazy", "csr-backed", "csc-lazy"]
)
def test_pca_of_lazy_or_backed_x_matches_in_memory(adata, tmp_path, fmt, mode):
    adata.X = adata.X.asformat(fmt)
    adata.write_zarr(base := tmp_path / "x.zarr")
    memory = run_step(load, InputPaths(base), fields=[("layers", None)])["adata"]
    other = run_step(load, InputPaths(base), fields=[("layers", None)], **{mode: [("layers", None)]})["adata"]
    memory, other = [
        run_step(pca, a, use=("layers", None), out=["obsm", "pca"], n_comps=3)["adata"] for a in (memory, other)
    ]
    np.testing.assert_allclose(np.abs(other.obsm["pca"]), np.abs(memory.obsm["pca"]), rtol=1e-4, atol=1e-4)


def lognormalized(n: int = 400, genes: int = 60):
    """Log-normalized counts of ``n`` cells in two batches, a mask of the cells to fit on, and genes whose variance
    differs between the masked cells and the rest."""
    rng = np.random.default_rng(0)
    scale = np.where(np.arange(genes) % 2, 1.0, 10.0)
    x = rng.poisson(rng.gamma(0.5, scale, (n, genes))).astype(np.float32)
    fit = rng.random(n) < 0.5
    x[~fit, : genes // 2] *= 30  # the held-out cells change which genes vary most
    obs = pd.DataFrame({"fit": fit, "batch": rng.choice(["p", "q"], n)}, index=[f"c{i}" for i in range(n)])
    return ad.AnnData(sp.csr_matrix(np.log1p(x)), obs=obs)


@pytest.mark.parametrize("flavor", ["seurat", "cell_ranger"])
@pytest.mark.parametrize("batch", [None, ["obs", "batch"]], ids=["one batch", "two batches"])
@pytest.mark.parametrize("mode", ["memory", "lazy"])
def test_hvg_are_scanpys_on_the_fitted_rows(tmp_path, mode, batch, flavor):
    adata = lognormalized()
    adata.write_zarr(path := tmp_path / "x.zarr")
    loaded = run_step(load, InputPaths(path), **({} if mode == "memory" else {"lazy": [["layers", None]]}))["adata"]
    loaded.obs["batch"] = loaded.obs["batch"].astype(str)  # as anndata:write keeps it: scanpy would make it categorical
    mask = ["obs", "fit"]
    loaded = run_step(
        highly_variable_genes,
        loaded,
        use=["layers", None],
        out=["var", "hvg"],
        n_top=10,
        flavor=flavor,
        mask_obs=mask,
        batch=batch,
    )["adata"]
    assert loaded.obs["batch"].dtype == "str"
    fit = adata[adata.obs["fit"].to_numpy()].copy()
    sc.pp.highly_variable_genes(fit, n_top_genes=10, flavor=flavor, batch=None if batch is None else A.obs["batch"])
    assert loaded.var["hvg"].dtype == bool
    np.testing.assert_array_equal(loaded.var["hvg"], fit.var["highly_variable"])
    everyone = adata.copy()
    sc.pp.highly_variable_genes(everyone, n_top_genes=10, flavor=flavor)
    assert not np.array_equal(loaded.var["hvg"], everyone.var["highly_variable"])  # the held-out rows are not fitted


def test_hvg_without_a_mask_fit_every_row():
    adata, everyone = lognormalized(), lognormalized()
    adata = run_step(highly_variable_genes, adata, use=["layers", None], out=["var", "hvg"], n_top=10)["adata"]
    sc.pp.highly_variable_genes(everyone, n_top_genes=10)
    np.testing.assert_array_equal(adata.var["hvg"], everyone.var["highly_variable"])


def test_hvg_with_batches_and_no_mask_leave_obs_alone():
    adata, everyone = lognormalized(), lognormalized()
    adata = run_step(
        highly_variable_genes, adata, use=["layers", None], out=["var", "hvg"], n_top=10, batch=["obs", "batch"]
    )["adata"]
    sc.pp.highly_variable_genes(everyone, n_top_genes=10, batch=A.obs["batch"])
    np.testing.assert_array_equal(adata.var["hvg"], everyone.var["highly_variable"])
    assert adata.obs["batch"].dtype == "str"


def test_hvg_with_batches_read_a_lazy_input_once(tmp_path, reads):
    adata = lognormalized()
    adata.write_zarr(path := tmp_path / "x.zarr")
    loaded = run_step(load, InputPaths(path), lazy=[["layers", None]])["adata"]
    reads.clear()
    loaded = run_step(
        highly_variable_genes, loaded, use=["layers", None], out=["var", "hvg"], n_top=10, batch=["obs", "batch"]
    )["adata"]
    assert sum(n for p, n in reads if p == "X/data") == adata.X.nnz


def test_hvg_refuse_fitted_rows_without_a_batch():
    adata = lognormalized()
    adata.obs["batch"] = adata.obs["batch"].where(~adata.obs["fit"] | (np.arange(adata.n_obs) > 0))
    adata.obs.loc[adata.obs_names[0], "fit"] = True
    with pytest.raises(ValueError, match="no value in some fitted rows"):
        run_step(
            highly_variable_genes,
            adata,
            use=["layers", None],
            out=["var", "hvg"],
            n_top=10,
            mask_obs=["obs", "fit"],
            batch=["obs", "batch"],
        )["adata"]


def test_hvg_refuse_a_backed_input(tmp_path):
    lognormalized().write_zarr(path := tmp_path / "x.zarr")
    loaded = run_step(load, InputPaths(path), backed=[["layers", None]])["adata"]
    with pytest.raises(TypeError, match="load it lazy"):
        run_step(highly_variable_genes, loaded, use=["layers", None], out=["var", "hvg"], n_top=5)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"use": ["layers", None], "out": ["var", "h"], "n_top": 0}, "positive integer"),
        ({"use": ["layers", None], "out": ["obs", "h"], "n_top": 5}, "out is one"),
        ({"use": ["obsm", "p"], "out": ["var", "h"], "n_top": 5}, "use is one"),
        ({"use": ["layers", None], "out": ["var", "h"], "n_top": 5, "flavor": "seuratt"}, "flavor is one of"),
    ],
    ids=["no genes", "out in obs", "use in obsm", "an unknown flavor"],
)
def test_hvg_parameters_are_checked_when_bound(params, message):
    with pytest.raises(ValueError, match=message):
        get_step("scanpy:highly_variable_genes").bind(params)
