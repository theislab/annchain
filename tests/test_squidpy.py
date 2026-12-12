import importlib.util

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from annchain import InputPaths, Plan, PlanError
from scipy.spatial import QhullError

from annchain_anndata import (
    add_mask,
    add_spatial_neighbors_delaunay,
    add_spatial_neighbors_knn,
    add_spatial_neighbors_radius,
    select,
    sort,
)
from annchain_anndata import load as load_step

X = ("layers", None)
BY = [["obs", "split"], ["obs", "sample"]]


MODES_OF_NEIGHBORS = pytest.mark.parametrize(
    ("step", "params"),
    [
        (add_spatial_neighbors_radius, {"radius": 20}),
        (add_spatial_neighbors_knn, {"n_neighs": 4}),
        (add_spatial_neighbors_delaunay, {}),
        (add_spatial_neighbors_delaunay, {"radius": 5}),
    ],
    ids=["radius", "knn", "delaunay", "delaunay-radius"],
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
def test_spatial_neighbors_never_cross_libraries_nor_reach_masked_rows(make_tissue, step, params):
    adata = make_tissue()
    adata.obs.loc[adata.obs_names[:5], "sample"] = np.nan  # no library: no neighbours
    add_mask(adata, use=X, out=["obs", "expressed"])
    step(adata, use=["obsm", "spatial"], key="nb", library=BY, mask_obs=["obs", "expressed"], **params)
    keep = adata.obs["expressed"].to_numpy() & adata.obs["sample"].notna().to_numpy()
    parts = [
        _alone(
            adata,
            np.flatnonzero(keep & (adata.obs["split"] == s).to_numpy() & (adata.obs["sample"] == t).to_numpy()),
            step.name.removeprefix("squidpy:add_"),
            params,
        )
        for s in ("train", "val")
        for t in ("s1", "s2", "s3")
    ]
    for kind, expected in zip(("connectivities", "distances"), (sum(p[i] for p in parts) for i in (0, 1)), strict=True):
        got = adata.obsp[f"nb_{kind}"]
        assert got.nnz > 0
        assert abs(got - expected).max() < 1e-6


def test_spatial_neighbors_follow_select_and_sort(make_tissue):
    """Building, then cutting and ordering, gives the graph built on the cut and ordered cells."""
    adata = make_tissue()
    add_mask(adata, use=X, out=["obs", "expressed"])
    params = {"use": ["obsm", "spatial"], "library": BY, "radius": 20}
    add_spatial_neighbors_radius(adata, mask_obs=["obs", "expressed"], **params)
    after = sort(select(adata, mask=["obs", "expressed"]), by=BY)
    rebuilt = after.copy()
    del rebuilt.obsp["spatial_connectivities"], rebuilt.obsp["spatial_distances"]
    add_spatial_neighbors_radius(rebuilt, **params)
    for kind in ("connectivities", "distances"):
        assert (after.obsp[f"spatial_{kind}"] != rebuilt.obsp[f"spatial_{kind}"]).nnz == 0


@pytest.mark.parametrize(
    ("name", "params", "message"),
    [
        ("radius", {"radius": 0}, "radius is a positive number"),
        ("delaunay", {"radius": -1}, "radius is a positive number"),
        ("radius", {"radius": [1, 5]}, "radius is a positive number"),
        ("radius", {"radius": True}, "radius is a positive number"),
        ("radius", {"radius": float("nan")}, "radius is a positive number"),
        ("knn", {"library": [["obs", "split"], ["obs", "split"]]}, "library repeats a column"),
        ("knn", {"n_neighs": 0}, "n_neighs is a positive integer"),
        ("knn", {"n_neighs": 2.5}, "n_neighs is a positive integer"),
        ("knn", {"radius": 5}, "takes no parameter"),
        ("radius", {}, "needs the parameters"),
        ("radius", {"radius": 5, "library": [["obsm", "spatial"]]}, "library names obs columns"),
        ("knn", {"mask_obs": ["var", "keep"]}, "mask_obs is one field of obs"),
    ],
)
def test_spatial_neighbors_refuse_bad_parameters(make_tissue, name, params, message):
    step = {
        "step": f"squidpy:add_spatial_neighbors_{name}",
        "inputs": {"adata": "a"},
        "use": ["obsm", "spatial"],
    } | params
    with pytest.raises(PlanError, match=message):
        Plan({"a": make_tissue()}, [step]).check()


def test_spatial_neighbors_with_no_row_to_connect_are_empty(make_tissue):
    adata = make_tissue()
    adata.obs["none"] = False
    add_spatial_neighbors_radius(adata, use=["obsm", "spatial"], mask_obs=["obs", "none"], radius=20)
    for kind in ("connectivities", "distances"):
        assert adata.obsp[f"spatial_{kind}"].shape == (adata.n_obs,) * 2 and adata.obsp[f"spatial_{kind}"].nnz == 0


@pytest.mark.parametrize("by_library", [True, False], ids=["library", "whole"])
def test_knn_refuses_a_library_too_small(make_tissue, by_library):
    adata = make_tissue() if by_library else make_tissue(6)
    adata.obs["lib"] = pd.Categorical(np.where(np.arange(adata.n_obs) < 6, "tiny", "big"))
    library = [["obs", "lib"]] if by_library else []
    with pytest.raises(ValueError, match="a library has 6 cells to connect; kNN with n_neighs=6 needs at least 7"):
        add_spatial_neighbors_knn(adata, use=["obsm", "spatial"], library=library)


@pytest.mark.parametrize("by_library", [True, False], ids=["library", "whole"])
def test_delaunay_names_a_library_too_small(make_tissue, by_library):
    adata = make_tissue() if by_library else make_tissue(2)
    adata.obs["lib"] = pd.Categorical(np.where(np.arange(adata.n_obs) < 2, "tiny", "big"))
    library = [["obs", "lib"]] if by_library else []
    where = r" of library \['tiny'\]" if by_library else ""
    with pytest.raises(ValueError, match=f"Delaunay needs cells that span 2 dimensions; the cells{where} do not"):
        add_spatial_neighbors_delaunay(adata, use=["obsm", "spatial"], library=library)


@pytest.mark.parametrize("by_library", [True, False], ids=["library", "whole"])
def test_delaunay_names_a_library_on_a_line(make_tissue, by_library):
    adata = make_tissue()
    line = np.arange(adata.n_obs) < 10
    adata.obsm["spatial"][line] = np.c_[np.arange(10.0), np.arange(10.0)]
    if not by_library:
        adata = adata[line].copy()
    adata.obs["lib"] = pd.Categorical(np.where(line[: adata.n_obs], "line", "plane"))
    library = [["obs", "lib"]] if by_library else []
    where = r" of library \['line'\]" if by_library else ""
    with pytest.raises(ValueError, match=f"Delaunay needs cells that span 2 dimensions; the cells{where} do not"):
        add_spatial_neighbors_delaunay(adata, use=["obsm", "spatial"], library=library)


def test_delaunay_passes_on_qhull_s_error_when_no_library_is_flat():
    adata = ad.AnnData(
        obs=pd.DataFrame(index=["a", "b", "c"]), obsm={"spatial": np.array([[0, 0], [1, 0], [2, 1e-14]])}
    )
    with pytest.raises(QhullError):
        add_spatial_neighbors_delaunay(adata, use=["obsm", "spatial"])


@pytest.mark.parametrize("mode", ["lazy", "backed"])
def test_spatial_neighbors_of_coordinates_left_on_disk(tmp_path, make_tissue, mode):
    adata = make_tissue()
    adata.write_zarr(store := tmp_path / "t.zarr")
    got = load_step(InputPaths(store), **{mode: [["obsm", "spatial"]]})
    assert not isinstance(got.obsm["spatial"], np.ndarray)
    add_spatial_neighbors_radius(got, use=["obsm", "spatial"], radius=20)
    add_spatial_neighbors_radius(adata, use=["obsm", "spatial"], radius=20)
    for kind in ("connectivities", "distances"):
        assert got.obsp[f"spatial_{kind}"].nnz > 0
        assert (got.obsp[f"spatial_{kind}"] != adata.obsp[f"spatial_{kind}"]).nnz == 0


def test_delaunay_connects_a_library_of_three_cells(make_tissue):
    adata = make_tissue(3)
    add_spatial_neighbors_delaunay(adata, use=["obsm", "spatial"])
    assert adata.obsp["spatial_connectivities"].nnz == 6  # a triangle, both ways


def test_a_radius_may_be_a_numpy_number():
    add_spatial_neighbors_radius.bind({"use": ["obsm", "spatial"], "radius": np.float32(20)})


def test_sparse_coordinates_are_refused_before_anything_runs(make_tissue):
    adata = make_tissue()
    adata.obsm["spatial"] = sp.csr_matrix(adata.obsm["spatial"])
    step = {"step": "squidpy:add_spatial_neighbors_knn", "inputs": {"adata": "a"}, "use": ["obsm", "spatial"]}
    with pytest.raises(PlanError, match=r"\[obsm, spatial\] is a csr_matrix; spatial neighbours take dense"):
        Plan({"a": adata}, [step]).check()


def test_spatial_neighbors_name_the_missing_extra(make_tissue, monkeypatch):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "squidpy" else find_spec(name, *a)
    )
    step = {"step": "squidpy:add_spatial_neighbors_knn", "inputs": {"adata": "a"}, "use": ["obsm", "spatial"]}
    with pytest.raises(PlanError, match=r"annchain-anndata\[squidpy\]"):
        Plan({"a": make_tissue()}, [step]).check()


def test_a_graph_built_before_a_sort_into_a_target_is_sorted_with_the_cells(tmp_path, make_tissue):
    make_tissue().write_zarr(store := tmp_path / "t.zarr")

    def chain(target=None, **load):
        return [
            {"step": "anndata:load", "inputs": {"source": "t"}, **load},
            {"step": "anndata:add_mask", "inputs": {"adata": "adata"}, "use": X, "out": ["obs", "expressed"]},
            {
                "step": "squidpy:add_spatial_neighbors_radius",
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

    memory = Plan({"t": InputPaths(store)}, chain()).run()["sorted"]
    streamed = Plan({"t": InputPaths(store)}, chain(str(tmp_path / "s.zarr"), backed=[X])).run()["sorted"]
    for kind in ("connectivities", "distances"):
        graph = streamed.obsp[f"spatial_{kind}"].to_memory()
        assert graph.nnz > 0 and (graph != memory.obsp[f"spatial_{kind}"]).nnz == 0
