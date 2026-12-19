import importlib.util

import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from annchain_core import InputPaths, Plan, PlanError
from plans import run_step

from annchain import (
    add_mask,
    add_spatial_neighbors_delaunay,
    add_spatial_neighbors_knn,
    add_spatial_neighbors_radius,
)
from annchain import load as load_step


def _alone(adata: ad.AnnData, rows: np.ndarray, builder: str, kwargs: dict) -> dict[str, sp.csr_matrix]:
    """``rows``' connectivities and distances built by squidpy on those cells alone."""
    import squidpy as sq

    part = ad.AnnData(obs=pd.DataFrame(index=rows.astype(str)), obsm={"spatial": adata.obsm["spatial"][rows]})
    result = getattr(sq.gr, builder)(part, copy=True, **kwargs)
    return {"connectivities": sp.csr_matrix(result.connectivities), "distances": sp.csr_matrix(result.distances)}


@pytest.mark.parametrize(
    ("step", "params"),
    [
        (add_spatial_neighbors_radius, {"radius": 20}),
        (add_spatial_neighbors_knn, {"n_neighs": 4}),
        (add_spatial_neighbors_delaunay, {}),
        (add_spatial_neighbors_delaunay, {"radius": 5}),
    ],
    ids=["radius", "knn", "delaunay", "delaunay-radius"],
)
def test_spatial_neighbors_never_cross_libraries_nor_reach_masked_rows(make_tissue, step, params):
    adata = make_tissue()
    adata.obs.loc[adata.obs_names[:5], "sample"] = np.nan  # no library: no neighbours
    adata = run_step(add_mask, adata, use=["layers", None], out=["obs", "expressed"])["adata"]
    adata = run_step(
        step,
        adata,
        use=["obsm", "spatial"],
        key="nb",
        library=[["obs", "split"], ["obs", "sample"]],
        mask_obs=["obs", "expressed"],
        **params,
    )["adata"]
    keep = adata.obs["expressed"].to_numpy() & adata.obs["sample"].notna().to_numpy()
    libraries = [
        np.flatnonzero(keep & (adata.obs["split"] == s).to_numpy() & (adata.obs["sample"] == t).to_numpy())
        for s in ("train", "val")
        for t in ("s1", "s2", "s3")
    ]
    for kind in ("connectivities", "distances"):
        got, within = adata.obsp[f"nb_{kind}"], 0
        for rows in libraries:
            expected = _alone(adata, rows, step.name.removeprefix("squidpy:add_"), params)[kind]
            assert abs(got[rows][:, rows] - expected).max() < 1e-6
            within += got[rows][:, rows].nnz
        assert got.nnz == within > 0  # no edge between libraries nor to a masked row


@pytest.mark.parametrize(
    ("name", "params", "message"),
    [
        ("delaunay", {"radius": -1}, "radius is a positive number"),
        ("delaunay", {"radius": True}, "radius is a positive number"),
        ("delaunay", {"radius": float("nan")}, "radius is a positive number"),
        ("radius", {"radius": None}, "radius is a positive number, got None"),
        ("knn", {"library": [["obs", "split"], ["obs", "split"]]}, "library repeats a column"),
        ("radius", {"radius": 5, "library": [["obsm", "spatial"]]}, "library is one field of obs"),
        ("knn", {"library": [["obs"]]}, "library is one field of obs"),
        ("knn", {"use": ["obs", "split"]}, r"use is one field of obsm"),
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


@pytest.mark.parametrize(
    ("step", "params"),
    [
        (add_spatial_neighbors_radius, {"radius": 20}),
        (add_spatial_neighbors_knn, {}),
        (add_spatial_neighbors_delaunay, {}),
    ],
    ids=["radius", "knn", "delaunay"],
)
def test_spatial_neighbors_with_no_row_to_connect_are_empty(make_tissue, step, params):
    adata, full = make_tissue(), make_tissue()
    adata.obs["none"] = False
    adata = run_step(step, adata, use=["obsm", "spatial"], mask_obs=["obs", "none"], **params)["adata"]
    full = run_step(step, full, use=["obsm", "spatial"], **params)["adata"]
    for kind in ("connectivities", "distances"):
        graph = adata.obsp[f"spatial_{kind}"]
        assert graph.shape == (adata.n_obs,) * 2 and graph.nnz == 0
        assert graph.dtype == full.obsp[f"spatial_{kind}"].dtype


@pytest.mark.parametrize("mode", ["lazy", "backed"])
def test_spatial_neighbors_of_coordinates_left_on_disk(tmp_path, make_tissue, reads, mode):
    adata = make_tissue()
    adata.write_zarr(store := tmp_path / "t.zarr")
    got = run_step(load_step, InputPaths(store), **{mode: [["obsm", "spatial"]]})["adata"]
    assert not isinstance(got.obsm["spatial"], np.ndarray)
    reads.clear()
    got = run_step(add_spatial_neighbors_radius, got, use=["obsm", "spatial"], radius=20)["adata"]
    assert [r for r in reads if r[0] == "obsm/spatial"] == [("obsm/spatial", 2 * adata.n_obs)]  # read once
    adata = run_step(add_spatial_neighbors_radius, adata, use=["obsm", "spatial"], radius=20)["adata"]
    for kind in ("connectivities", "distances"):
        assert got.obsp[f"spatial_{kind}"].nnz > 0
        assert (got.obsp[f"spatial_{kind}"] != adata.obsp[f"spatial_{kind}"]).nnz == 0


@pytest.mark.parametrize(
    ("step", "params"),
    [
        (add_spatial_neighbors_radius, {"radius": np.float32(20)}),
        (add_spatial_neighbors_radius, {"radius": np.int64(20)}),
        (add_spatial_neighbors_delaunay, {"radius": np.float32(20)}),
        (add_spatial_neighbors_knn, {"n_neighs": np.int64(4)}),
    ],
    ids=["radius-float32", "radius-int64", "delaunay-float32", "knn-int64"],
)
def test_a_parameter_may_be_a_numpy_number(make_tissue, step, params):
    numpy, plain = make_tissue(), make_tissue()
    numpy = run_step(step, numpy, use=["obsm", "spatial"], **params)["adata"]
    plain = run_step(step, plain, use=["obsm", "spatial"], **{k: v.item() for k, v in params.items()})["adata"]
    assert (numpy.obsp["spatial_distances"] != plain.obsp["spatial_distances"]).nnz == 0


@pytest.mark.parametrize(
    ("make", "what"),
    [
        (sp.csr_matrix, "a csr_matrix"),
        (lambda x: da.from_array(sp.csr_matrix(x)), "lazy, a dask array of csr_matrix blocks"),
    ],
)
def test_sparse_coordinates_are_refused(make_tissue, make, what):
    adata = make_tissue()
    adata.obsm["spatial"] = make(adata.obsm["spatial"])
    step = {"step": "squidpy:add_spatial_neighbors_knn", "inputs": {"adata": "a"}, "use": ["obsm", "spatial"]}
    with pytest.raises(TypeError, match=rf"\[obsm, spatial\] is {what}; spatial neighbours take dense"):
        Plan({"a": adata}, [step]).run()


def test_spatial_neighbors_name_the_missing_extra(make_tissue, monkeypatch):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "squidpy" else find_spec(name, *a)
    )
    step = {"step": "squidpy:add_spatial_neighbors_knn", "inputs": {"adata": "a"}, "use": ["obsm", "spatial"]}
    with pytest.raises(PlanError, match=r"annchain\[squidpy\]"):
        Plan({"a": make_tissue()}, [step]).check()


@pytest.mark.parametrize(
    ("step", "params"),
    [
        (add_spatial_neighbors_radius, {"radius": 20}),
        (add_spatial_neighbors_knn, {}),
        (add_spatial_neighbors_delaunay, {}),
    ],
    ids=["radius", "knn", "delaunay"],
)
def test_coordinates_default_to_obsm_spatial(make_tissue, step, params):
    adata, given = make_tissue(), make_tissue()
    plan = Plan(
        {"adata": adata}, [{"step": step.name, "inputs": {"adata": "adata"}, **params}], returns={"adata": None}
    )
    assert plan.check()[0]["reads"]["adata"][0] == ["obsm", "spatial"]
    assert plan.steps[0].to_dict()["use"] == ["obsm", "spatial"]  # a plan file names it, as every default
    adata = plan.run()["adata"]
    given = run_step(step, given, use=["obsm", "spatial"], **params)["adata"]
    for kind in ("connectivities", "distances"):
        assert (adata.obsp[f"spatial_{kind}"] != given.obsp[f"spatial_{kind}"]).nnz == 0
