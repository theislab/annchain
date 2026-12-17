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
    """Each row scaled to ``target_sum`` total counts, then ``log1p``.

    scanpy's ``normalize_total`` and ``log1p``, on a float32 copy of ``use``; sparse stays sparse, in its format (scanpy
    makes CSC into CSR, which is converted back).

    Parameters
    ----------
    use
        The counts to normalize.
    out
        The field to write.
    target_sum
        The total each row is scaled to.
    log1p
        Take ``log1p`` after scaling.

    Notes
    -----
    Takes ``use`` in memory only, a numpy array or a SciPy sparse matrix; lazy or backed is refused (read it with
    ``anndata:add_materialized``). Copies ``use`` as float32 and writes float32, dense or sparse as ``use`` is.

    Examples
    --------
    - {step: "anndata:add_normalized", inputs: {adata: adata}, use: [layers, null], out: [layers, lognorm]}
    - {step: "anndata:add_normalized", inputs: {adata: adata}, use: [layers, counts], out: [layers, norm], log1p: false}
    """
    import scanpy as sc

    x = in_memory(adata[use], "use", use)
    tmp = ad.AnnData(x.astype(np.float32))  # scanpy works in place, on this copy
    sc.pp.normalize_total(tmp, target_sum=target_sum)
    if log1p:
        sc.pp.log1p(tmp)
    y: Any = tmp.X
    HANDLER.put(adata, out, y if isinstance(x, np.ndarray) else y.asformat(x.format))  # scanpy makes CSC into CSR
