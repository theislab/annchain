import numpy as np
import pytest
from annchain import PathReference

from annchain.anndata import load
from annchain_extra import add_mask, add_normalized, add_pca, add_split_labels, add_whitening, add_zscore


def fitted(adata):
    add_split_labels(
        adata,
        group_by=["drug"],
        shared={"drug": "control"},
        out=["obs", "split"],
        seed=1,
    )
    add_mask(adata, use=["obs", "split"], values=["train", "all"], out=["obs", "is_fit"])
    add_pca(
        adata,
        use=("layers", None),
        mask_var=["var", "shared"],
        mask_obs=["obs", "is_fit"],
        out=["obsm", "pca"],
        n_comps=3,
    )
    add_zscore(adata, use=["obsm", "pca"], mask_obs=["obs", "is_fit"], out=["obsm", "pca_z"])
    add_whitening(adata, use=["obsm", "pca_z"], mask_obs=["obs", "is_fit"], out=["obsm", "state"])
    return adata


def test_fitted_steps_fit_on_mask_rows_only(adata, make):
    a = fitted(adata)
    fit = a.obs["is_fit"].to_numpy()
    assert (a.varm["pca"][~a.var["shared"].to_numpy()] == 0).all()
    np.testing.assert_allclose(a.obsm["pca_z"][fit].mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(np.cov(a.obsm["state"][fit], rowvar=False), np.eye(3), atol=1e-3)

    # held-out rows changed, differently per column: nothing fitted may move
    changed = make()
    x = changed.X.toarray()
    x[~fit] = x[~fit] * np.arange(1, 7) * 10 + 100
    changed.X = x
    b = fitted(changed)
    np.testing.assert_allclose(b.uns["pca"]["mean"], a.uns["pca"]["mean"], rtol=1e-5)
    np.testing.assert_allclose(np.abs(b.varm["pca"]), np.abs(a.varm["pca"]), atol=1e-8)
    np.testing.assert_allclose(b.uns["pca_z"]["std"], a.uns["pca_z"]["std"], rtol=1e-4)
    np.testing.assert_allclose(
        np.abs(b.uns["state"]["matrix"]),
        np.abs(a.uns["state"]["matrix"]),
        rtol=1e-3,
        atol=1e-5,
    )


def test_fitted_values(adata):
    rng = np.random.default_rng(1)
    adata.obs["fit"] = rng.random(adata.n_obs) < 0.5
    x = adata.X.toarray().astype(np.float64)
    add_pca(adata, use=("layers", None), mask_obs=["obs", "fit"], out=["obsm", "pca"], n_comps=6)
    rows = adata.obs["fit"].to_numpy()
    mean = x[rows].mean(0)
    np.testing.assert_allclose(adata.uns["pca"]["mean"], mean)
    np.testing.assert_allclose(adata.obsm["pca"], (x - mean) @ adata.varm["pca"], rtol=1e-4, atol=1e-4)  # centred
    np.testing.assert_allclose(adata.uns["pca"]["variance_ratio"].sum(), 1, rtol=1e-6)  # all 6 components
    add_zscore(adata, use=("layers", None), mask_obs=["obs", "fit"], out=["layers", "z"])
    np.testing.assert_allclose(adata.uns["z"]["std"], x[rows].std(0))
    np.testing.assert_allclose(adata.layers["z"], (x - mean) / x[rows].std(0), rtol=1e-5, atol=1e-5)


def test_normalized_values(adata):
    x = adata.X.toarray().astype(np.float64)
    add_normalized(adata, use=("layers", None), out=["layers", "lognorm"], target_sum=100)
    expected = np.log1p(x / x.sum(1, keepdims=True) * 100)
    np.testing.assert_allclose(adata.layers["lognorm"].toarray(), expected, rtol=1e-5)
    add_normalized(adata, use=("layers", None), out=["layers", "norm"], log1p=False)
    np.testing.assert_allclose(adata.layers["norm"].toarray().sum(1), 1e4, rtol=1e-5)


@pytest.mark.parametrize("mode", ["lazy", "backed"])
def test_pca_of_lazy_or_backed_x_matches_in_memory(base, mode):
    memory = load(PathReference(base), fields=[("layers", None)], impl="anndata")
    other = load(PathReference(base), fields=[("layers", None)], impl="zarrs", **{mode: [("layers", None)]})
    for a in (memory, other):
        add_pca(a, use=("layers", None), out=["obsm", "pca"], n_comps=3)
    np.testing.assert_allclose(np.abs(other.obsm["pca"]), np.abs(memory.obsm["pca"]), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("method", ["zca", "pca", "cholesky"])
def test_whitened_columns_have_identity_covariance(adata, method):
    add_whitening(adata, use=("layers", None), out=["layers", "w"], method=method)
    np.testing.assert_allclose(np.cov(adata.layers["w"], rowvar=False), np.eye(adata.n_vars), atol=1e-4)


def test_zarrs_load_and_write_match_anndata(base, tmp_path):
    from annchain.anndata import write

    loaded = {i: load(PathReference(base), impl=i) for i in ("anndata", "zarrs")}
    for i, a in loaded.items():
        write(a, target=tmp_path / f"{i}.zarr", impl=i)
    a, b = (load(PathReference(tmp_path / f"{i}.zarr"), impl="anndata") for i in loaded)
    assert (a.X != loaded["zarrs"].X).nnz == 0
    assert (a.X != b.X).nnz == 0
    assert a.obs.equals(b.obs)
    assert a.var.equals(b.var)
