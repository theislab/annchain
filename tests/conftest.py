import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

DRUGS = [f"d{i}" for i in range(10)] + ["control"]


def make_adata() -> ad.AnnData:
    """220 cells, 20 per drug (controls included), 6 markers, 4 of them shared."""
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({"drug": np.repeat(DRUGS, 20)}, index=[f"c{i}" for i in range(len(DRUGS) * 20)])
    var = pd.DataFrame(
        {"shared": [True, True, False, True, False, True]},
        index=[f"m{i}" for i in range(6)],
    )
    x = rng.poisson(5, (len(obs), 6)).astype(np.float32) + rng.standard_normal((len(obs), 6)).astype(np.float32) ** 2
    return ad.AnnData(sp.csr_matrix(x), obs=obs, var=var)


@pytest.fixture
def adata() -> ad.AnnData:
    return make_adata()


@pytest.fixture
def base(tmp_path):
    make_adata().write_zarr(path := tmp_path / "data.zarr")
    return path


@pytest.fixture
def make():
    """A fresh copy of the test data, for tests that build a second one."""
    return make_adata
