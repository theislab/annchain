from __future__ import annotations

from collections.abc import Collection
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from annchain_core import step
from annchain_core.fields.utils import format_field
from anndata.acc import AdRef

from annchain._utils import (
    field_in,
    mask,
    tuple_path,
)


def assign(groups: Collection[Any], *, test=(), val=(), test_frac=0.0, val_frac=0.0, seed=0) -> dict[Any, str]:
    """Group -> label. Explicit ``test`` / ``val`` groups win; otherwise whole groups are drawn at random."""
    groups = sorted(groups, key=str)
    if len(test) > 0 or len(val) > 0:
        if len(unknown := (set(test) | set(val)) - set(groups)) > 0:
            raise ValueError(f"{sorted(unknown, key=str)} are not groups; groups are {groups}")
        return {g: "test" if g in test else "val" if g in val else "train" for g in groups}
    order = np.random.default_rng(seed).permutation(groups)
    n_test, n_val = round(test_frac * len(order)), round(val_frac * len(order))
    if (test_frac > 0 and n_test == 0) or (val_frac > 0 and n_val == 0) or 0 < len(order) <= n_test + n_val:
        raise ValueError(f"{len(order)} groups are too few for test_frac={test_frac}, val_frac={val_frac}")
    return {g: "test" if i < n_test else "val" if i < n_test + n_val else "train" for i, g in enumerate(order)}


def _check_split(
    out: AdRef,
    group_by: list[AdRef],
    shared: AdRef | None,
    test: Collection[str],
    val: Collection[str],
    test_frac: float,
    val_frac: float,
) -> None:
    field_in("out", out, ("obs",))
    field_in("shared", shared, ("obs",))
    if len(outside := [format_field(p) for p in map(tuple_path, group_by) if len(p) != 2 or p[0] != "obs"]) > 0:
        raise ValueError(f"group_by names obs columns, got {', '.join(outside)}")
    if (len(test) > 0 or len(val) > 0) and len(group_by) == 0:
        raise ValueError("test and val name groups; give group_by")
    if len(both := sorted(set(test) & set(val), key=str)) > 0:
        raise ValueError(f"{both} are both test and val groups")
    if not (0 <= test_frac <= 1 and 0 <= val_frac <= 1):  # used or not: a value outside is a mistake
        raise ValueError(f"fractions are between 0 and 1: test_frac={test_frac}, val_frac={val_frac}")
    if len(test) == 0 and len(val) == 0 and test_frac + val_frac >= 1:
        raise ValueError(f"test_frac + val_frac is {test_frac + val_frac}, which leaves nothing to train on")


@step(
    "anndata:add_split_labels",
    reads={"adata": ["group_by", "shared"]},
    writes={"adata": ["out"]},
    validate_params=_check_split,
)
def add_split_labels(
    adata: ad.AnnData,
    *,
    out: AdRef,
    group_by: list[AdRef] = [],  # noqa: B006
    shared: AdRef | None = None,
    test: Collection[str] = (),
    val: Collection[str] = (),
    test_frac: float = 0.2,
    val_frac: float = 0.1,
    seed: int = 0,
) -> dict[str, pd.Categorical]:
    """``train`` / ``val`` / ``test`` per row into an obs column; nothing is cut.

    With ``group_by``, whole groups (values of one column, or combinations of several, written ``"a|b"``) are held out:
    the named ``test`` / ``val`` groups, or fractions of this store's groups, drawn with numpy's ``default_rng(seed)``
    from the groups sorted by name: ``round(test_frac * n_groups)`` are test and ``round(val_frac * n_groups)`` val.
    Groups too few to give each non-zero fraction one group and leave one to train on are refused. Without
    ``group_by``, each row is drawn at random: test with probability ``test_frac``, val with ``val_frac``. Rows where
    the obs mask ``shared`` is true get ``all``: usable by every split, e.g. controls; they are left out of the groups
    drawn.

    Writes a categorical column of categories ``train``, ``val``, ``test``,
    ``all`` and ``none``.

    Parameters
    ----------
    out
        The obs column to write.
    group_by
        Obs columns whose values, or combinations of values, are held out whole.
    shared
        A boolean obs column; rows where it is true get ``all``.
    test
        The groups to hold out as test. With ``test`` or ``val``, the fractions are not used.
    val
        The groups to hold out as val.
    test_frac
        The fraction of groups (or rows) drawn as test.
    val_frac
        The fraction of groups (or rows) drawn as val.
    seed
        The random seed.

    Examples
    --------
    - {step: "anndata:add_split_labels", inputs: {adata: adata}, out: [obs, split], group_by: [[obs, drug]], shared: [obs, is_control], test: [drug_a], val: [drug_b]}
    - {step: "anndata:add_split_labels", inputs: {adata: adata}, out: [obs, split], group_by: [[obs, donor], [obs, plate]], test_frac: 0.2, val_frac: 0.1, seed: 1}
    - {step: "anndata:add_split_labels", inputs: {adata: adata}, out: [obs, split], test_frac: 0.1, val_frac: 0.1}
    """
    is_shared = np.zeros(adata.n_obs, dtype=bool) if shared is None else mask(adata, shared)
    if len(group_by) > 0:
        cols: pd.DataFrame = adata.obs[[tuple_path(column)[1] for column in group_by]]  # type: ignore[assignment]  # in memory
        name = cols.iloc[:, 0].astype(object) if len(group_by) == 1 else cols.astype(str).agg("|".join, axis=1)
        table = assign(set(name[~is_shared]), test=test, val=val, test_frac=test_frac, val_frac=val_frac, seed=seed)
        labels = name.map(table).to_numpy(dtype=object)
    else:
        draw = np.random.default_rng(seed).random(adata.n_obs)
        labels = np.where(draw < test_frac, "test", np.where(draw < test_frac + val_frac, "val", "train"))
    labels = np.where(is_shared, "all", labels)
    return {"out": pd.Categorical(labels, categories=["train", "val", "test", "all", "none"])}
