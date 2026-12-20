"""``annchain``: chains from a shell or a workflow engine.

VALUEs are YAML, so a field is its JSON list: --set out='[obsm, pca]'.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from annchain_core import Chain, InputPaths, Plan, PlanError, PlanStep, get_step, installed_steps

from annchain._preflight import preflight


def _pairs(items: list[str], what: str) -> dict[str, str]:
    out = {}
    for s in items:
        key, sep, value = s.partition("=")
        if not sep or not key:
            raise SystemExit(f"{what} takes KEY=VALUE, got {s!r}")
        out[key] = value
    return out


def _absolute(p: str | Path, folder: str | Path | None) -> Path:
    return (Path(folder or ".") / p).resolve()


def main(argv: list[str] | None = None) -> None:
    """Run the ``annchain`` command."""
    argv = sys.argv[1:] if argv is None else argv
    tokens = argv[argv.index("then") + 1 :] if "then" in argv else []
    argv = argv[: argv.index("then")] if "then" in argv else argv

    parser = argparse.ArgumentParser(
        prog="annchain", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("bind", help="what a step reads and writes with these parameters, as JSON")
    p.add_argument("step")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p = sub.add_parser("check", help="check a chain, every problem at once")
    p.add_argument("chain", type=Path)
    p = sub.add_parser("chain", help="run a chain, from a file or inline (steps after 'then')")
    p.add_argument("-f", "--file", type=Path)
    p.add_argument("--plan", help="run only this plan of the file")
    p.add_argument("--input", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--target", action="append", default=[], metavar="PATH=PATH")
    sub.add_parser("list", help="installed steps")
    a = parser.parse_args(argv)

    try:
        if a.command == "bind":
            params = {k: yaml.safe_load(v) for k, v in _pairs(a.set, "--set").items()}
            try:
                bound = get_step(a.step).bind(params)
            except (KeyError, TypeError, ValueError) as e:
                raise SystemExit(e.args[0] if e.args else str(e)) from None
            print(json.dumps(bound, indent=2))
        elif a.command == "check":
            for plan_name, steps in Chain.load(a.chain).check(preflight=preflight).items():
                for d in steps:
                    shown = {"plan": plan_name, "step": d["step"], "reads": d["reads"], "writes": d["writes"]}
                    print(json.dumps(shown))
        elif a.command == "chain":
            if a.file and tokens:
                raise SystemExit("give a chain file (-f) or inline steps after 'then', not both")
            if not a.file and not tokens:
                raise SystemExit("give a chain file (-f) or inline steps after 'then'")
            if not a.file and (a.plan or a.target):
                raise SystemExit("--plan and --target choose in a chain file; inline steps are one plan")
            inputs = {k: yaml.safe_load(v) for k, v in _pairs(a.input, "--input").items()}
            if not a.file:  # STEP k=v ... then STEP k=v ...; a key naming one of the step's inputs binds it
                inline: list[PlanStep] = []
                segment: list[str] = []
                for t in [*tokens, "then"]:
                    if t != "then":
                        segment.append(t)
                        continue
                    if not segment:
                        raise SystemExit("an empty step between 'then's")
                    step_name, *kv = segment
                    step_inputs = set(get_step(step_name).inputs)
                    pairs = {k: yaml.safe_load(v) for k, v in _pairs(kv, step_name).items()}
                    given = {k: v for k, v in pairs.items() if k in step_inputs}
                    params = {k: v for k, v in pairs.items() if k not in step_inputs}
                    inline.append(PlanStep(step_name, inputs=given, params=params))
                    segment = []
                plan = Plan.from_dict({"inputs": inputs, "steps": inline}, folder=Path.cwd())
                plan.run(preflight=preflight)
                return
            chain = Chain.load(a.file)
            name = a.plan or (next(iter(chain.plans)) if len(chain.plans) == 1 else None)
            if (inputs or a.target) and name is None:
                raise SystemExit("--input and --target replace one plan's; name it with --plan")
            if name is not None:
                if name not in chain.plans:
                    raise SystemExit(f"no plan {name!r}; the plans are {list(chain.plans)}")
                plan = chain.plans[name]
                if unknown := sorted(set(inputs) - set(plan.inputs)):
                    raise SystemExit(f"plan {name!r} has no inputs {unknown}; they are {list(plan.inputs)}")
                for k, v in inputs.items():
                    paths = v if isinstance(v, list) else [v]
                    if len(paths) == 0 or not all(isinstance(p, str) for p in paths):
                        raise SystemExit(f"--input {k} takes a path or a list of them, got {v!r}")
                    plan.inputs[k] = InputPaths(_absolute(p, None) for p in paths)
                for old, new in _pairs(a.target, "--target").items():
                    found = [
                        (s, k)
                        for s in plan.steps
                        for k in get_step(s.step).targets
                        if (v := s.params.get(k)) is not None  # a path, or {path:, overwrite:}
                        and _absolute(v["path"] if isinstance(v, dict) else v, plan.folder)
                        == _absolute(old, plan.folder)
                    ]
                    if not found:
                        raise SystemExit(f"plan {name!r} writes no target {old}")
                    for s, k in found:  # an overwrite target stays one
                        path = str(Path(new).resolve())
                        s.params[k] = {**s.params[k], "path": path} if isinstance(s.params[k], dict) else path
            chain.run(only=a.plan, preflight=preflight)
        else:
            print("\n".join(installed_steps()))
    except PlanError as e:
        raise SystemExit(f"the chain has problems:\n{e}") from None
