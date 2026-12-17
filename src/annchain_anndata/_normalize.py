from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
from annchain import step
from anndata.acc import GraphAcc, LayerAcc, MultiAcc

from annchain_anndata._fields import ARRAY_SLOTS, HANDLER, check_out_fits_use, field_in, in_memory


def _check_normalized(use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc) -> None:
    field_in("use", use, ARRAY_SLOTS)
    field_in("out", out)
    check_out_fits_use(use, out)


@step(
    "anndata:add_normalized",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_normalized,
)
def add_normalized(
    adata: ad.AnnData,
    *,
    use: LayerAcc | MultiAcc | GraphAcc,
    out: LayerAcc | MultiAcc | GraphAcc,
    target_sum: float = 1e4,
    log1p: bool = True,
):
    """Each row scaled to ``target_sum`` total counts, then ``log1p``, as float32; sparse stays sparse, in its format."""
    import scanpy as sc

    x = in_memory(adata[use], "use", use)
    tmp = ad.AnnData(x.astype(np.float32))  # scanpy works in place, on this copy
    sc.pp.normalize_total(tmp, target_sum=target_sum)
    if log1p:
        sc.pp.log1p(tmp)
    y: Any = tmp.X
    HANDLER.put(adata, out, y if isinstance(x, np.ndarray) else y.asformat(x.format))  # scanpy makes CSC into CSR
