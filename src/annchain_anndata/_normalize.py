from __future__ import annotations

from typing import Any

import numpy as np

from annchain import AnnDataPort, register_implementation, step
from annchain._fields import Field, get, put
from annchain.types import CPU_ARRAYS


@step(
    "scanpy:add_normalized",
    inputs={"adata": AnnDataPort(reads=["use"])},
    outputs={"adata": AnnDataPort(writes=["out"])},
    impl="scanpy",
)
def add_normalized(adata, *, use: Field, out: Field, target_sum: float = 1e4, log1p: bool = True) -> None:
    """Each row scaled to ``target_sum`` total counts, then ``log1p`` (scanpy's); sparse stays sparse."""
    import anndata as ad
    import scanpy as sc

    tmp = ad.AnnData(get(adata, use).copy())  # scanpy works in place, on this copy
    sc.pp.normalize_total(tmp, target_sum=target_sum)
    if log1p:
        sc.pp.log1p(tmp)
    y: Any = tmp.X
    put(adata, out, y.astype(np.float32))


register_implementation(add_normalized, accepts={"adata": {"use": CPU_ARRAYS}})
