from __future__ import annotations

from typing import Any

import anndata as ad
import numpy as np
from annchain_core import step
from anndata.acc import GraphAcc, LayerAcc, MultiAcc
from fast_array_utils import types as fau

from annchain._preflight import representations
from annchain._utils import ARRAY_SLOTS, check_out_fits_use, field_in, in_memory


def _check_use_out(use: LayerAcc | MultiAcc | GraphAcc, out: LayerAcc | MultiAcc | GraphAcc) -> None:
    field_in("use", use, ARRAY_SLOTS)
    field_in("out", out)
    check_out_fits_use(use, out)


def _scanpy_pp(adata: ad.AnnData, use: LayerAcc | MultiAcc | GraphAcc, name: str, **kwargs) -> np.ndarray | fau.CSBase:
    """Scanpy's ``pp.{name}`` of ``use`` as float32, on a copy; sparse stays sparse, in its format."""
    import scanpy as sc

    x = in_memory(adata[use], "use", use)
    tmp = ad.AnnData(x.astype(np.float32))  # scanpy works in place, on this copy
    getattr(sc.pp, name)(tmp, **kwargs)
    y: Any = tmp.X
    return y if isinstance(x, np.ndarray) else y.asformat(x.format)  # scanpy makes CSC into CSR


@representations(accepts={"use": {"memory"}}, produces={"out": "memory"})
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
) -> dict[str, np.ndarray | fau.CSBase]:
    """Each row scaled to ``target_sum`` total counts.

    scanpy's ``normalize_total``; sparse stays sparse, in its format.

    Takes ``use`` in memory only, a numpy array or a SciPy sparse matrix; lazy or backed is refused (load it without
    ``lazy`` or ``backed``). Writes float32.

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


@representations(accepts={"use": {"memory"}}, produces={"out": "memory"})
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
) -> dict[str, np.ndarray | fau.CSBase]:
    """``log(1 + x)``.

    scanpy's ``log1p``; sparse stays sparse, in its format.

    Takes ``use`` in memory only, a numpy array or a SciPy sparse matrix; lazy or backed is refused (load it without
    ``lazy`` or ``backed``). Writes float32.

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
