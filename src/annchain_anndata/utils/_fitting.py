"""What the steps that fit on selected rows share: the checks of ``use``, ``out`` and ``mask_obs``, and the rows."""

from __future__ import annotations

import anndata as ad
import numpy as np
from anndata.acc import AdRef, GraphAcc, LayerAcc, MultiAcc
from fast_array_utils import types as fau

from annchain_anndata.utils._fields import ARRAY_SLOTS, check_out_fits_use, field_in, in_memory, mask, path


def dense(adata: ad.AnnData, use: LayerAcc | MultiAcc | GraphAcc) -> np.ndarray:
    x = in_memory(adata[use], "use", use)
    return np.asarray(x.toarray() if isinstance(x, fau.CSBase) else x, dtype=np.float64)


def check_fit(use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc, mask_obs: AdRef | None) -> None:
    field_in("use", use, ARRAY_SLOTS)
    field_in("out", out, ("layers", "obsm"))
    if path(out) == ("layers", None):
        raise ValueError("out also names what is fitted in uns, so it is not X")
    field_in("mask_obs", mask_obs, ("obs",))


def check_fit_in_shape(
    use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc, mask_obs: AdRef | None
) -> None:
    check_fit(use, out, mask_obs)
    check_out_fits_use(use, out)


def fitted_rows(adata, mask_obs: AdRef | None) -> np.ndarray:
    rows = np.ones(adata.n_obs, bool) if mask_obs is None else mask(adata, mask_obs)
    if (n := rows.sum()) < 2:
        what = "the data has" if mask_obs is None else f"mask_obs {list(path(mask_obs))} selects"
        raise ValueError(f"{what} {n} rows; a fit needs at least 2")
    return rows
