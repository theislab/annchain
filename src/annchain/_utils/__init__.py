"""What the steps of every library share: the ``anndata:anndata`` type's field handler and field checks, and fitting."""

from annchain._utils._fields import (
    ARRAY_ENCODINGS,
    ARRAY_SLOTS,
    HANDLER,
    RAW_ERROR,
    SLOTS,
    accessor,
    adata_fields,
    check_out_fits_use,
    check_positive_int,
    field_in,
    in_memory,
    is_backed,
    kind,
    mask,
    path,
    project_fields,
)
from annchain._utils._fitting import check_fit, check_fit_in_shape, dense, fitted_rows

__all__ = [
    "ARRAY_ENCODINGS",
    "ARRAY_SLOTS",
    "HANDLER",
    "RAW_ERROR",
    "SLOTS",
    "accessor",
    "adata_fields",
    "check_fit",
    "check_fit_in_shape",
    "check_out_fits_use",
    "check_positive_int",
    "dense",
    "field_in",
    "fitted_rows",
    "in_memory",
    "is_backed",
    "kind",
    "mask",
    "path",
    "project_fields",
]
