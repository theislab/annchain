"""Optional checks of how AnnData arrays reach a step."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Literal

import anndata as ad
import numpy as np
from annchain_core import BoundStep, Plan, PlanError, Step
from annchain_core.fields.utils import format_field
from fast_array_utils import types as fau

from annchain._utils import ARRAY_SLOTS, is_backed

type Mode = Literal["memory", "lazy", "backed"]
type Sources = dict[tuple, tuple[Mode | None, str]]
_MODES = {"memory", "lazy", "backed"}
# A pair identifies the input and read parameter whose mode the result preserves.
_RULES: dict[Step, tuple[dict[str, frozenset[Mode]], dict[str, Mode | tuple[str, str]]]] = {}


@dataclass(frozen=True)
class SameRepresentationAs:
    """In ``produces``, preserve the representation of one array read through parameter ``name``."""

    name: str


def representations(
    *,
    accepts: Mapping[str, Set[Mode]] | None = None,
    produces: Mapping[str, Mode | SameRepresentationAs] | None = None,
) -> Callable[[Step], Step]:
    """Describe array representations for preflight. Place above ``@step``.

    ``accepts`` maps read parameters to sets of modes. ``produces`` maps write parameters or
    new output names to a mode or ``SameRepresentationAs(read_parameter)``. Modes are ``memory``, ``lazy`` (Dask) and ``backed``.
    The step still checks its actual arguments when it runs.
    """
    reads = {key: frozenset(modes) for key, modes in (accepts or {}).items()}

    def decorate(step: Step) -> Step:
        if not isinstance(step, Step):
            raise TypeError("place @representations above @step")
        if step in _RULES:
            raise ValueError(f"{step.name} already declares representations")
        for key, modes in reads.items():
            if not any(key in entries for entries in step.reads.values()) or not modes or not modes <= _MODES:
                raise ValueError(f"{step.name}: invalid accepts entry {key!r} with modes {sorted(modes)}")
        writes: dict[str, Mode | tuple[str, str]] = {}
        for key, mode in (produces or {}).items():
            if key not in step.outputs and not any(key in entries for entries in step.writes.values()):
                raise ValueError(f"{step.name}: invalid produces entry {key!r}")
            if isinstance(mode, SameRepresentationAs):
                inputs = [inp for inp, entries in step.reads.items() if mode.name in entries]
                if len(inputs) != 1:
                    raise ValueError(f"{step.name}: {mode!r} must name a read parameter of one input")
                writes[key] = inputs[0], mode.name
            elif mode in _MODES:
                writes[key] = mode
            else:
                raise ValueError(f"{step.name}: invalid produces mode {mode!r} for {key!r}")
        _RULES[step] = reads, writes
        return step

    return decorate


def _paths(bound: BoundStep, key: str) -> tuple[tuple, ...]:
    value = bound.field_paths[key]
    if value is None:
        return ()
    return value if key in bound.step.lists else (value,)


def _source(fields: Sources, value: object, path: tuple) -> tuple[Mode | None, str]:
    for prefix in (path, path[:1], ()):
        if prefix in fields:
            return fields[prefix]
    # Accessing a view or a backed AnnData can read data. Leave those checks to the step.
    if isinstance(value, ad.AnnData) and not value.is_view and not value.isbacked:
        x = getattr(value, path[0])[path[1]]
        if isinstance(x, fau.DaskArray):
            return "lazy", "plan input"
        if is_backed(x):
            return "backed", "plan input"
        if isinstance(x, np.ndarray | fau.CSBase):
            return "memory", "plan input"
    return None, "plan input"


def preflight(plan: Plan, steps: Sequence[BoundStep]) -> None:
    """Reject known representation conflicts. Use as ``plan.check(preflight=preflight)`` or with ``run``."""
    from annchain.anndata import load, select_fields, sort

    # Later writes override a load's defaults, including when their own representation is unknown.
    modes: dict[str, Sources] = {}
    inputs = dict(plan.inputs)
    problems = []
    for i, (call, bound) in enumerate(zip(plan.steps, steps, strict=True), 1):
        step = bound.step
        origin = f"step {i} ({step.name})"
        accepts, declared = _RULES.get(step, ({}, {}))
        # Resolve against the inputs before adding any of this step's writes.
        produces: dict[str, Mode | None] = {}
        for key, rule in declared.items():
            if isinstance(rule, str):
                produces[key] = rule
                continue
            inp, param = rule
            src = call.inputs[inp]
            if not isinstance(src, str) or param in step.lists:
                raise PlanError(f"{origin}: SameRepresentationAs({param!r}) requires a single field of one object")
            path = bound.field_paths[param]
            if path is not None and len(path) == 2 and path[0] in ARRAY_SLOTS:
                produces[key] = _source(modes.get(src, {}), inputs.get(src), path)[0]

        for inp, binding in call.inputs.items():
            reads = [
                (key, path, allowed)
                for key, allowed in accepts.items()
                if key in step.reads.get(inp, ())
                for path in _paths(bound, key)
                if len(path) == 2 and path[0] in ARRAY_SLOTS
            ]
            writes: dict[tuple, Mode | None] = dict.fromkeys(bound.writes.get(inp, ()))
            for key, mode in produces.items():
                if key in step.writes.get(inp, ()):
                    writes.update(dict.fromkeys(_paths(bound, key), mode))

            names = [binding] if isinstance(binding, str) else binding.values()
            for name in names:
                fields = modes.setdefault(name, {})
                for key, path, allowed in reads:
                    actual, source = _source(fields, inputs.get(name), path)
                    if actual is not None and actual not in allowed:
                        problems.append(
                            f"{origin}: {key} {format_field(path)} of {name!r} is {actual} from {source}, "
                            f"expected {' or '.join(sorted(allowed))}"
                        )
                for path, produced in writes.items():
                    if len(path) == 1:  # A new slot supersedes hints for fields dropped by select_fields.
                        for old in [f for f in fields if f[:1] == path]:
                            del fields[old]
                    fields[path] = produced, origin

        for out in bound.outputs:
            name = call.outputs.get(out, out)
            if step is load:
                fields = {(): ("memory", origin)}
                for path in _paths(bound, "lazy"):
                    fields[path] = "lazy", origin
                for path in _paths(bound, "backed"):
                    fields[path] = "backed", origin
                modes[name] = fields
            elif step is select_fields:
                src = call.inputs["adata"]
                assert isinstance(src, str)
                modes[name] = modes[src].copy()
                inputs[name] = inputs.get(src)
            elif step is sort:
                # A stored DataFrame under obsm or varm is still read into memory.
                modes[name] = (
                    {(slot,): ("backed", origin) for slot in ("layers", "obsp", "varp")}
                    if bound.targets
                    else {(): ("memory", origin)}
                )
            elif out in produces:
                modes[name] = {(): (produces[out], origin)}
    if problems:
        raise PlanError("\n".join(problems))
