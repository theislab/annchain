"""Optional checks of how AnnData arrays reach a step."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from typing import Literal

import anndata as ad
import numpy as np
from annchain_core import BoundStep, Plan, PlanError, PlanStep, Step
from annchain_core.fields.utils import format_field
from fast_array_utils import types as fau

from annchain._utils import ARRAY_SLOTS, is_backed

type Mode = Literal["memory", "lazy", "backed"]
type _Accepts = dict[str, frozenset[Mode]]
# A pair identifies the input and read parameter whose mode the result preserves.
type _Produces = dict[str, Mode | tuple[str, str]]
_MODES = {"memory", "lazy", "backed"}
# obsm and varm can hold DataFrames, so an output-wide promise about arrays isn't enough there.
_ARRAY_ONLY = ("layers", "obsp", "varp")
_RULES: dict[str, tuple[_Accepts, _Produces]] = {}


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
    new output names to a mode or ``SameRepresentationAs(read_parameter)``. Rules apply only to
    individually named array fields. Modes are ``memory``, ``lazy`` (Dask) and ``backed``.
    The step still checks its actual arguments when it runs.
    """
    reads = {key: frozenset(modes) for key, modes in (accepts or {}).items()}

    def decorate(step: Step) -> Step:
        if not isinstance(step, Step):
            raise TypeError("place @representations above @step")
        if step.name in _RULES:
            raise ValueError(f"{step.name} already declares representations")
        for key, modes in reads.items():
            if not any(key in entries for entries in step.reads.values()) or not modes or not modes <= _MODES:
                raise ValueError(f"{step.name}: invalid accepts entry {key!r} with modes {sorted(modes)}")
        writes: _Produces = {}
        for key, mode in (produces or {}).items():
            written = any(key in entries for entries in step.writes.values())
            if written and key in step.outputs:
                raise ValueError(f"{step.name}: {key!r} in produces names both a write parameter and an output")
            if not written and key not in step.outputs:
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
        _RULES[step.name] = reads, writes
        return step

    return decorate


def _array_paths(bound: BoundStep, key: str) -> tuple[tuple, ...]:
    """Only individually named array fields participate in plugin rules."""
    value = bound.field_paths[key]
    if value is None:
        return ()
    paths = value if key in bound.step.lists else (value,)
    return tuple(p for p in paths if len(p) == 2 and p[0] in ARRAY_SLOTS)


@dataclass(frozen=True)
class _Hint:
    mode: Mode | None
    origin: str
    # A representation alone doesn't say how Zarr will encode the field (e.g. string arrays).
    backed_after_sort: bool = False


@dataclass
class _Arrays:
    """Known representations of one plan object, with its caller-supplied value if available."""

    value: object = None
    fields: dict[tuple, _Hint] = field(default_factory=dict)
    sorted_at: str | None = None

    def source(self, path: tuple) -> _Hint:
        for prefix in (path, path[:1]):
            if prefix in self.fields:
                return self.fields[prefix]
        # Accessing a view or a backed AnnData can read data. Leave those checks to the step.
        value = self.value
        mode: Mode | None = None
        if isinstance(value, ad.AnnData) and not value.is_view and not value.isbacked:
            x = getattr(value, path[0])[path[1]]
            if isinstance(x, fau.DaskArray):
                mode = "lazy"
            elif is_backed(x):
                mode = "backed"
            elif isinstance(x, np.ndarray | fau.CSBase):
                mode = "memory"
            if self.sorted_at:
                return _Hint("backed" if mode and x.dtype.kind in "biufc" else None, self.sorted_at)
        return _Hint(mode, "plan input")


def _output(call: PlanStep, bound: BoundStep, arrays: dict[str, _Arrays], origin: str) -> _Arrays:
    """Infer a new object's array modes when they depend on parameters or an input."""
    if bound.name == "anndata:select_fields" or (bound.name == "anndata:sort" and bound.targets):
        src = call.inputs["adata"]
        assert isinstance(src, str)
        source = arrays[src]
        if not bound.targets:
            return replace(source, fields=source.fields.copy())
        fields = {
            p: _Hint("backed" if h.backed_after_sort else None, origin, h.backed_after_sort)
            for p, h in source.fields.items()
        }
        return _Arrays(source.value, fields, sorted_at=origin)
    result = _Arrays()
    if bound.name == "anndata:load":
        for mode in ("lazy", "backed"):
            for path in bound.field_paths[mode]:
                result.fields[path] = _Hint(mode, origin, backed_after_sort=True)
    if bound.name in {"anndata:load", "anndata:select", "anndata:sort"}:
        for slot in _ARRAY_ONLY:
            result.fields.setdefault((slot,), _Hint("memory", origin))
    return result


def preflight(plan: Plan, steps: Sequence[BoundStep]) -> None:
    """Reject known representation conflicts. Use as ``plan.check(preflight=preflight)`` or with ``run``."""
    # Later writes override a load's defaults, including when their own representation is unknown.
    arrays = {name: _Arrays(value) for name, value in plan.inputs.items()}
    problems = []
    for i, (call, bound) in enumerate(zip(plan.steps, steps, strict=True), 1):
        step = bound.step
        origin = f"step {i} ({step.name})"
        accepts, declared = _RULES.get(step.name, ({}, {}))
        # Resolve against the inputs before adding any of this step's writes.
        produces: dict[str, _Hint] = {}
        numeric = step.name in {"scanpy:normalize_total", "scanpy:log1p", "scanpy:pca"}
        for key, rule in declared.items():
            mode: Mode | None
            if isinstance(rule, str):
                mode = rule
            else:
                inp, param = rule
                src = call.inputs[inp]
                if not isinstance(src, str) or param in step.lists:
                    raise PlanError(f"{origin}: SameRepresentationAs({param!r}) requires a single field of one object")
                if not (source_paths := _array_paths(bound, param)):
                    continue
                mode = arrays[src].source(source_paths[0]).mode
                if mode and param in accepts and mode not in accepts[param]:
                    continue  # Don't propagate a representation the step rejects.
            produces[key] = _Hint(mode, origin, backed_after_sort=numeric)

        for inp, binding in call.inputs.items():
            reads = [
                (key, path, allowed)
                for key, allowed in accepts.items()
                if key in step.reads.get(inp, ())
                for path in _array_paths(bound, key)
            ]
            writes = dict.fromkeys(bound.writes.get(inp, ()), _Hint(None, origin))
            for key, hint in produces.items():
                if key in step.writes.get(inp, ()):
                    writes.update(dict.fromkeys(_array_paths(bound, key), hint))

            names = [binding] if isinstance(binding, str) else binding.values()
            for name in names:
                fields = arrays[name].fields
                for key, path, allowed in reads:
                    actual = arrays[name].source(path)
                    if actual.mode is not None and actual.mode not in allowed:
                        problems.append(
                            f"{origin}: {key} {format_field(path)} of {name!r} is {actual.mode} from {actual.origin}, "
                            f"expected {' or '.join(sorted(allowed))}"
                        )
                # A new slot supersedes hints for fields dropped by select_fields.
                if any(len(p) == 1 for p in writes):
                    for old in [p for p in fields if p[:1] in writes]:
                        del fields[old]
                fields.update(writes)

        for out, (_, paths) in bound.outputs.items():
            name = call.outputs.get(out, out)
            arrays[name] = _output(call, bound, arrays, origin)
            if out in produces and isinstance(paths, tuple):
                for path in paths:
                    if len(path) == 2 and path[0] in _ARRAY_ONLY:
                        arrays[name].fields[path] = produces[out]
    if problems:
        raise PlanError("\n".join(problems))
