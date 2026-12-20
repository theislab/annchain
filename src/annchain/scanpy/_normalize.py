from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
from annchain_core import step
from annchain_core.fields.utils import format_field
from anndata.acc import GraphAcc, LayerAcc, MultiAcc
from fast_array_utils import types as fau

from annchain._preflight import SameRepresentationAs, representations
from annchain._utils import ARRAY_SLOTS, check_out_fits_use, field_in, kind, tuple_path

type _Array = np.ndarray | fau.CSBase | fau.DaskArray


def _check_use_out(use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc) -> None:
    field_in("use", use, ARRAY_SLOTS)
    field_in("out", out)
    check_out_fits_use(use, out)


def _scanpy_pp(adata: ad.AnnData, use: LayerAcc | MultiAcc | GraphAcc, name: str, **kwargs) -> _Array:
    """Scanpy's ``pp.{name}`` of ``use`` as float32, on a copy; sparse stays sparse, in its format."""
    import scanpy as sc

    x = adata[use]
    if isinstance(x, fau.DaskArray) and isinstance(x._meta, np.ndarray | fau.CSBase):
        # Dask astype can return x unchanged. Copy each block because sparse log1p can merge duplicates.
        work = x.map_blocks(lambda block: block.astype(np.float32), dtype=np.float32)
    elif isinstance(x, np.ndarray | fau.CSBase):
        work = x.astype(np.float32)
    else:
        raise TypeError(f"use {format_field(tuple_path(use))} is {kind(x)}; expected NumPy or SciPy, in memory or lazy")
    tmp = ad.AnnData(work)
    getattr(sc.pp, name)(tmp, **kwargs)
    y: Any = tmp.X
    return y.asformat(x.format) if isinstance(x, fau.CSBase) else y  # scanpy makes CSC into CSR


@representations(accepts={"use": {"memory", "lazy"}}, produces={"out": SameRepresentationAs("use")})
@step(
    "scanpy:normalize_total",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_use_out,
)
def normalize_total(
    adata: ad.AnnData,
    *,
    use: LayerAcc | MultiAcc | GraphAcc,
    out: LayerAcc | MultiAcc | GraphAcc,
    target_sum: float = 1e4,
) -> dict[str, _Array]:
    """Each row scaled to ``target_sum`` total counts.

    scanpy's ``normalize_total``; sparse stays sparse, in its format.

    Takes NumPy arrays or SciPy sparse matrices in memory or as Dask blocks. Writes float32.
    Lazy input stays lazy. Load backed arrays with ``lazy`` before using this step.

    Parameters
    ----------
    use
        The counts to normalize.
    out
        The field to write.
    target_sum
        The total each row is scaled to.

    Examples
    --------
    - {step: "scanpy:normalize_total", inputs: {adata: adata}, use: [layers, counts], out: [layers, norm]}
    """
    return {"out": _scanpy_pp(adata, use, "normalize_total", target_sum=target_sum)}


@representations(accepts={"use": {"memory", "lazy"}}, produces={"out": SameRepresentationAs("use")})
@step(
    "scanpy:log1p",
    reads={"adata": ["use"]},
    writes={"adata": ["out"]},
    validate_params=_check_use_out,
)
def log1p(
    adata: ad.AnnData,
    *,
    use: LayerAcc | MultiAcc | GraphAcc,
    out: LayerAcc | MultiAcc | GraphAcc,
) -> dict[str, _Array]:
    """``log(1 + x)``.

    scanpy's ``log1p``; sparse stays sparse, in its format.

    Takes NumPy arrays or SciPy sparse matrices in memory or as Dask blocks. Writes float32.
    Lazy input stays lazy. Load backed arrays with ``lazy`` before using this step.

    Parameters
    ----------
    use
        The array to transform, such as normalized counts.
    out
        The field to write.

    Examples
    --------
    - {step: "scanpy:log1p", inputs: {adata: adata}, use: [layers, norm], out: [layers, lognorm]}
    """
    return {"out": _scanpy_pp(adata, use, "log1p")}
