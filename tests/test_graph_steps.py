"""The steps a spatial-graph chain needs: drop empty cells, order the cells, build per-library neighbours."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from annchain import InputPaths, Plan, PlanError
from zarrs import ZarrsCodecPipeline

from annchain_anndata import add_mask, add_spatial_neighbors, memory_size, select, sort
from annchain_anndata import load as load_step

X = ("layers", None)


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
def store(tmp_path):
    tissue().write_zarr(path := tmp_path / "tissue.zarr")
    return path


MODES = pytest.mark.parametrize("mode", [{}, {"lazy": [X]}, {"backed": [X]}], ids=["memory", "lazy", "backed"])


@MODES
@pytest.mark.parametrize("axis", ["obs", "var"])
def test_nonzero_mask_marks_rows_and_columns_with_an_entry(tmp_path, monkeypatch, mode, axis):
    import annchain_anndata._labels as labels

    monkeypatch.setattr(labels, "BLOCK_ROWS", 7)  # many blocks of rows, the last one short
    adata = tissue(60)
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
    got = load_step(InputPaths(tmp_path / "t.zarr"), fields=[X], **mode)
    add_mask(got, use=X, out=[axis, "expressed"])
    assert getattr(got, axis)["expressed"].dtype == bool
    np.testing.assert_array_equal(getattr(got, axis)["expressed"], expected)


@MODES
def test_nonzero_mask_of_no_rows(tmp_path, mode):
    tissue()[:0].copy().write_zarr(tmp_path / "t.zarr")
    adata = load_step(InputPaths(tmp_path / "t.zarr"), fields=[X], **mode)
    add_mask(adata, use=X, out=["obs", "expressed"])
    assert adata.obs["expressed"].shape == (0,)


@pytest.mark.parametrize(
    ("use", "out", "message"),
    [
        (["varm", "pca"], ["obs", "e"], "use is one field of"),
        (["obsm", "spatial"], ["var", "e"], "use is one field of"),
        (X, ["layers", "e"], "out is one field of"),
    ],
    ids=["varm-to-obs", "obsm-to-var", "out-not-an-axis"],
)
def test_nonzero_mask_refuses_a_field_of_another_axis(use, out, message):
    step = {"step": "anndata:add_mask", "inputs": {"adata": "a"}, "use": use, "out": out}
    with pytest.raises(PlanError, match=message):
        Plan({"a": tissue()}, [step]).check()


def test_nonzero_mask_of_varm_marks_features():
    adata = tissue()
    pca = np.ones((adata.n_vars, 3))
    pca[2] = 0
    adata.varm["pca"] = pca
    add_mask(adata, use=["varm", "pca"], out=["var", "loaded"])
    np.testing.assert_array_equal(adata.var["loaded"], np.arange(adata.n_vars) != 2)


@pytest.mark.parametrize("step", ["anndata:add_mask", "anndata:sort"])
def test_a_backed_csc_matrix_is_refused(tmp_path, step):
    adata = tissue()
    adata.X = adata.X.tocsc()
    adata.write_zarr(tmp_path / "t.zarr")
    params = (
        {"use": X, "out": ["obs", "e"]}
        if step == "anndata:add_mask"
        else {"by": BY, "target": str(tmp_path / "s.zarr")}
    )
    steps = [
        {"step": "anndata:load", "inputs": {"source": "t"}, "backed": [X]},
        {"step": step, "inputs": {"adata": "adata"}, **params},
    ]
    with pytest.raises(PlanError, match="anndata:csc-dataset"):
        Plan({"t": InputPaths(tmp_path / "t.zarr")}, steps).check()


def test_a_backed_sparse_field_is_opened_under_zarrs(store):
    """Its arrays are opened at load, so a later step's reads go through zarrs whichever step reads it first."""
    x = load_step(InputPaths(store), fields=[X], backed=[X]).X
    for part in (x._indices, x._data):  # anndata has no public accessor for them; indptr is read into memory
        assert isinstance(part.async_array.codec_pipeline, ZarrsCodecPipeline)


BY = [["obs", "split"], ["obs", "sample"]]


def _chain(source: str, target=None, **load) -> list[dict]:
    """Drop empty cells, build each (split, sample)'s graph, sort: in memory, or streamed into ``target``."""
    return [
        {"step": "anndata:load", "inputs": {"source": source}, **load},
        {"step": "anndata:add_mask", "inputs": {"adata": "adata"}, "use": X, "out": ["obs", "expressed"]},
        {
            "step": "squidpy:add_spatial_neighbors",
            "inputs": {"adata": "adata"},
            "use": ["obsm", "spatial"],
            "library": BY,
            "mask_obs": ["obs", "expressed"],
            "radius": 20,
        },
        {
            "step": "anndata:sort",
            "inputs": {"adata": "adata"},
            "by": BY,
            "mask": ["obs", "expressed"],
            "target": target,
        },
    ]


def test_a_sort_into_a_target_writes_what_the_in_memory_sort_makes(tmp_path, monkeypatch):
    import annchain_anndata._reshape as reshape

    monkeypatch.setattr(reshape, "BLOCK_ROWS", 97)  # many blocks, the last one short
    adata = tissue()
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["meta"] = pd.DataFrame({"depth": np.arange(adata.n_obs)}, index=adata.obs_names)
    adata.varm["pca"] = np.arange(adata.n_vars * 2.0).reshape(-1, 2)
    adata.uns["note"] = "kept"
    adata.uns["features"] = np.arange(3.0)  # an array outside X, layers and obsm stays in memory
    adata.write_zarr(store := tmp_path / "t.zarr")
    memory = Plan({"t": InputPaths(store)}, _chain("t")).run()["sorted"]
    target = tmp_path / "sorted.zarr"
    streamed = Plan({"t": InputPaths(store)}, _chain("t", str(target), backed=[X, ["layers", "counts"]])).run()[
        "sorted"
    ]
    assert isinstance(streamed.X, ad.abc.CSRDataset)
    assert (streamed.obs_names == memory.obs_names).all()
    pd.testing.assert_frame_equal(streamed.obs, memory.obs, check_index_type=False)
    assert (streamed.X.to_memory() != memory.X).nnz == 0
    assert (streamed.layers["counts"].to_memory() != memory.layers["counts"]).nnz == 0
    np.testing.assert_array_equal(streamed.obsm["spatial"][...], memory.obsm["spatial"])
    np.testing.assert_array_equal(streamed.obsm["meta"]["depth"], memory.obsm["meta"]["depth"])
    np.testing.assert_array_equal(streamed.varm["pca"][...], adata.varm["pca"])
    assert streamed.uns["note"] == "kept"
    np.testing.assert_array_equal(streamed.uns["features"], adata.uns["features"])
    graph = streamed.obsp["spatial_connectivities"].to_memory()
    assert graph.nnz > 0 and (graph != memory.obsp["spatial_connectivities"]).nnz == 0
    keys = memory.obs["split"].astype(str) + "/" + memory.obs["sample"].astype(str)
    assert (keys != keys.shift()).sum() == keys.nunique()  # each (split, sample) is one run of rows
    assert memory.obs["expressed"].all() and memory.n_obs == (np.diff(tissue().X.indptr) > 0).sum()


@pytest.mark.parametrize(
    ("load", "sort_by", "message"),
    [
        ({"lazy": [X]}, BY, "annchain:dask-scipy-csr"),
        ({}, [["var", "name"]], "a sort into a target orders cells"),
    ],
    ids=["lazy", "var"],
)
def test_a_sort_into_a_target_refuses_lazy_fields_and_features(store, tmp_path, load, sort_by, message):
    steps = [
        {"step": "anndata:load", "inputs": {"source": "t"}, "fields": [X, ["obs"], ["var"]], **load},
        {
            "step": "anndata:sort",
            "inputs": {"adata": "adata"},
            "by": sort_by,
            "target": str(tmp_path / "s.zarr"),
        },
    ]
    with pytest.raises(PlanError, match=message):
        Plan({"t": InputPaths(store)}, steps).check()


def test_a_sort_into_a_target_refuses_an_h5ad_target(store, tmp_path):
    steps = [
        {"step": "anndata:load", "inputs": {"source": "t"}},
        {"step": "anndata:sort", "inputs": {"adata": "adata"}, "by": BY, "target": str(tmp_path / "s.h5ad")},
    ]
    with pytest.raises(PlanError, match="is a zarr store, not .h5ad"):
        Plan({"t": InputPaths(store)}, steps).check()


def test_a_sort_into_a_target_streams_a_dense_backed_array(tmp_path, monkeypatch):
    import annchain_anndata._reshape as reshape

    monkeypatch.setattr(reshape, "BLOCK_ROWS", 97)
    adata = tissue()
    adata.X = adata.X.toarray()
    adata.write_zarr(tmp_path / "t.zarr")
    steps = [
        {"step": "anndata:load", "inputs": {"source": "t"}, "backed": [X]},
        {"step": "anndata:sort", "inputs": {"adata": "adata"}, "by": BY, "target": str(tmp_path / "s.zarr")},
    ]
    streamed = Plan({"t": InputPaths(tmp_path / "t.zarr")}, steps).run()["sorted"]
    expected = sort(adata, by=BY)
    np.testing.assert_array_equal(streamed.X[...], expected.X)
    assert (streamed.obs_names == expected.obs_names).all()


MODES_OF_NEIGHBORS = pytest.mark.parametrize(
    ("params", "builder", "kwargs"),
    [
        ({"radius": 20}, "spatial_neighbors_radius", {"radius": 20}),
        ({"n_neighs": 4}, "spatial_neighbors_knn", {"n_neighs": 4}),
        ({"delaunay": True}, "spatial_neighbors_delaunay", {}),
    ],
    ids=["radius", "knn", "delaunay"],
)


def _alone(adata: ad.AnnData, rows: np.ndarray, builder: str, kwargs: dict) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """``rows``' connectivities and distances built by squidpy on those cells alone, as n_obs x n_obs matrices."""
    import squidpy as sq

    part = ad.AnnData(obs=pd.DataFrame(index=rows.astype(str)), obsm={"spatial": adata.obsm["spatial"][rows]})
    result = getattr(sq.gr, builder)(part, copy=True, **kwargs)
    out = []
    for m in (result.connectivities, result.distances):
        m = sp.coo_matrix(m)
        out.append(sp.csr_matrix((m.data, (rows[m.row], rows[m.col])), shape=(adata.n_obs,) * 2))
    return tuple(out)


@MODES_OF_NEIGHBORS
def test_spatial_neighbors_never_cross_libraries_nor_reach_masked_rows(params, builder, kwargs):
    adata = tissue()
    adata.obs.loc[adata.obs_names[:5], "sample"] = np.nan  # no library: no neighbours
    add_mask(adata, use=X, out=["obs", "expressed"])
    add_spatial_neighbors(
        adata,
        use=["obsm", "spatial"],
        library=[["obs", "split"], ["obs", "sample"]],
        mask_obs=["obs", "expressed"],
        **params,
    )
    keep = adata.obs["expressed"].to_numpy() & adata.obs["sample"].notna().to_numpy()
    parts = [
        _alone(
            adata,
            np.flatnonzero(keep & (adata.obs["split"] == s).to_numpy() & (adata.obs["sample"] == t).to_numpy()),
            builder,
            kwargs,
        )
        for s in ("train", "val")
        for t in ("s1", "s2", "s3")
    ]
    for kind, expected in zip(("connectivities", "distances"), (sum(p[i] for p in parts) for i in (0, 1)), strict=True):
        got = adata.obsp[f"spatial_{kind}"]
        assert got.nnz > 0
        assert abs(got - expected).max() < 1e-6


def test_spatial_neighbors_follow_select_and_sort():
    """Building, then cutting and ordering, gives the graph built on the cut and ordered cells."""
    adata = tissue()
    add_mask(adata, use=X, out=["obs", "expressed"])
    library = [["obs", "split"], ["obs", "sample"]]
    params = {"use": ["obsm", "spatial"], "library": library, "radius": 20}
    add_spatial_neighbors(adata, mask_obs=["obs", "expressed"], **params)
    after = sort(select(adata, mask=["obs", "expressed"]), by=library)
    rebuilt = after.copy()
    del rebuilt.obsp["spatial_connectivities"], rebuilt.obsp["spatial_distances"]
    add_spatial_neighbors(rebuilt, **params)
    assert (after.obsp["spatial_connectivities"] != rebuilt.obsp["spatial_connectivities"]).nnz == 0


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"radius": 0}, "radius is positive"),
        ({"n_neighs": 0}, "n_neighs is at least 1"),
        ({"radius": 5, "library": [["obsm", "spatial"]]}, "library names obs columns"),
        ({"radius": 5, "mask_obs": ["var", "keep"]}, "mask_obs is one field of obs"),
    ],
)
def test_spatial_neighbors_refuse_bad_parameters(params, message):
    step = {"step": "squidpy:add_spatial_neighbors", "inputs": {"adata": "a"}, "use": ["obsm", "spatial"]} | params
    with pytest.raises(PlanError, match=message):
        Plan({"a": tissue()}, [step]).check()


def test_spatial_neighbors_with_no_row_to_connect_are_empty():
    adata = tissue()
    adata.obs["none"] = False
    add_spatial_neighbors(adata, use=["obsm", "spatial"], mask_obs=["obs", "none"], radius=20)
    for kind in ("connectivities", "distances"):
        assert adata.obsp[f"spatial_{kind}"].shape == (adata.n_obs,) * 2 and adata.obsp[f"spatial_{kind}"].nnz == 0


@pytest.mark.parametrize("by_library", [True, False], ids=["library", "whole"])
def test_knn_refuses_a_library_too_small(by_library):
    adata = tissue() if by_library else tissue(6)
    adata.obs["lib"] = pd.Categorical(np.where(np.arange(adata.n_obs) < 6, "tiny", "big"))
    library = [["obs", "lib"]] if by_library else []
    with pytest.raises(ValueError, match="a library has 6 cells to connect; kNN with n_neighs=6 needs more"):
        add_spatial_neighbors(adata, use=["obsm", "spatial"], library=library, n_neighs=6)


def test_spatial_neighbors_name_the_missing_extra(monkeypatch):
    import importlib.util

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "squidpy" else find_spec(name, *a)
    )
    step = {"step": "squidpy:add_spatial_neighbors", "inputs": {"adata": "a"}, "use": ["obsm", "spatial"], "radius": 5}
    with pytest.raises(PlanError, match=r"annchain-anndata\[squidpy\]"):
        Plan({"a": tissue()}, [step]).check()


def test_memory_size_counts_what_a_load_reads_into_memory(store):
    adata = tissue()
    x = adata.X.data.nbytes + adata.X.indices.nbytes + adata.X.indptr.nbytes
    assert memory_size(store, [X]) == x
    assert memory_size(store, [X, ["obsm", "spatial"]]) == x + adata.obsm["spatial"].nbytes
    assert memory_size(store, [X, ["obsm", "spatial"]], lazy=[X]) == adata.obsm["spatial"].nbytes
    assert memory_size(store, [X, ["obsm", "spatial"]], backed=[X]) == adata.obsm["spatial"].nbytes
    categories = len(adata.obs["split"].cat.categories) * np.dtypes.StringDType().itemsize
    assert memory_size(store, [["obs", "split"]]) == adata.obs["split"].cat.codes.nbytes + categories


def test_memory_size_of_an_h5ad(tmp_path):
    adata = tissue()
    adata.write_h5ad(path := tmp_path / "t.h5ad")
    assert memory_size(path, [X]) == adata.X.data.nbytes + adata.X.indices.nbytes + adata.X.indptr.nbytes


@pytest.mark.parametrize(
    ("fields", "kw", "error"),
    [([["obsm", "nope"]], {}, KeyError), ([["obs", "split"]], {"lazy": [["obs", "split"]]}, ValueError)],
    ids=["missing", "lazy-column"],
)
def test_memory_size_refuses_what_a_load_refuses(store, fields, kw, error):
    with pytest.raises(error):
        memory_size(store, fields, **kw)
