import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr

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


def tissue(n: int = 600) -> ad.AnnData:
    """Cells of three samples on a plane, each sample's cells in train and val, a tenth of them with no counts."""
    rng = np.random.default_rng(0)
    x = sp.random(n, 8, density=0.4, format="csr", random_state=0, dtype=np.float32)
    empty = np.ones(n, dtype=np.float32)
    empty[rng.choice(n, n // 10, replace=False)] = 0
    x = sp.csr_matrix(sp.diags(empty) @ x)
    x.eliminate_zeros()
    obs = pd.DataFrame(
        {
            "split": pd.Categorical(rng.choice(["train", "val"], n), categories=["train", "val"]),
            "sample": pd.Categorical(rng.choice(["s1", "s2", "s3"], n)),
        },
        index=[f"c{i}" for i in range(n)],
    )
    return ad.AnnData(x, obs=obs, obsm={"spatial": rng.random((n, 2)) * 100})


@pytest.fixture
def make_tissue():
    return tissue


@pytest.fixture
def reads(monkeypatch) -> list[tuple[str, int]]:
    """Each read of a zarr array from now on: its path in the store and how many elements it read."""
    seen = []

    def spy(read):
        def spied(self, *args, **kwargs):
            out = read(self, *args, **kwargs)
            seen.append((self.path, np.size(out)))
            return out

        return spied

    for name in ("get_basic_selection", "get_orthogonal_selection", "get_coordinate_selection", "get_mask_selection"):
        monkeypatch.setattr(zarr.Array, name, spy(getattr(zarr.Array, name)))
    return seen
