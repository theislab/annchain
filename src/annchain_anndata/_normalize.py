from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
from annchain import implementation, step
from annchain.fields import Field

from annchain_anndata._fields import ARRAY_FORMS_IN_MEMORY, HANDLER, check_out_fits_use, field_in, ref


def _check_normalized(p) -> None:
    field_in(p, "use")
    field_in(p, "out")
    check_out_fits_use(p, "use", "out")


@step(
    "anndata:add_normalized",
    default="scanpy",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_normalized,
)
def add_normalized(
    adata: ad.AnnData,
    *,
    use: Field,
    out: Field,
    target_sum: float = 1e4,
    log1p: bool = True,
):
    """Each row scaled to ``target_sum`` total counts, then ``log1p``, as float32; sparse stays sparse, in its format."""


@implementation(
    add_normalized,
    name="scanpy",
    accepts={"adata": {"use": ARRAY_FORMS_IN_MEMORY}},
    produces=lambda p, inputs: {"adata": {"out": inputs["adata"].get(p["use"]) or ARRAY_FORMS_IN_MEMORY}},
)
def _add_normalized(adata, *, use, out, target_sum, log1p):
    import scanpy as sc

    x = adata[ref(use)]
    tmp = ad.AnnData(x.astype(np.float32))  # scanpy works in place, on this copy
    sc.pp.normalize_total(tmp, target_sum=target_sum)
    if log1p:
        sc.pp.log1p(tmp)
    y: Any = tmp.X
    HANDLER.put(adata, out, y if isinstance(x, np.ndarray) else y.asformat(x.format))  # scanpy makes CSC into CSR
