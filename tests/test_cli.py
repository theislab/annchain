import ast
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import yaml

from annchain._cli import main


def chain_file(base: Path, folder: Path) -> Path:
    """Two plans: `prep` masks the controls into a store; `use` reads the dataset and that store as one AnnData."""
    load = lambda fields: {"step": "anndata:load", "inputs": {"source": "raw"}, "fields": fields}  # noqa: E731
    plans = {
        "prep": {
            "inputs": {"raw": str(base)},
            "steps": [
                load([["obs", "drug"]]),
                {"step": "anndata:add_mask", "inputs": {"adata": "adata"}, "use": ["obs", "drug"],
                 "values": ["control"], "out": ["obs", "is_control"]},  # fmt: skip
                {"step": "anndata:write", "inputs": {"adata": "adata"}, "target": "mask.zarr",
                 "fields": [["obs", "is_control"]]},  # fmt: skip
            ],
        },
        "use": {
            "inputs": {"raw": [str(base), "mask.zarr"]},
            "steps": [
                load([["obs", "drug"], ["obs", "is_control"]]),
                {"step": "anndata:add_split_labels", "inputs": {"adata": "adata"}, "out": ["obs", "split"],
                 "group_by": [["obs", "drug"]], "shared": ["obs", "is_control"]},  # fmt: skip
                {"step": "anndata:write", "inputs": {"adata": "adata"}, "target": "split.zarr",
                 "fields": [["obs", "split"]]},  # fmt: skip
            ],
        },
    }
    (f := folder / "chain.yml").write_text(yaml.safe_dump({"plans": plans}, sort_keys=False))
    return f


def test_list_bind_and_check(base, tmp_path, capsys):
    main(["list"])
    main(["bind", "anndata:add_mask", "--set", "use=[obs, drug]", "--set", "values=[control]", "--set", "out=[obs, m]"])
    main(["check", str(chain_file(base, tmp_path))])
    shown = capsys.readouterr().out
    assert "\nanndata:add_mask\n" in shown  # list
    assert '"step": "anndata:add_mask"' in shown and '"out": [\n' in shown  # bind, as JSON
    assert '{"plan": "prep", "step": "anndata:load"' in shown  # check: what each step reads and writes


def test_one_plan_at_a_time_with_staged_paths(base, tmp_path, monkeypatch):
    f = chain_file(base, tmp_path)
    monkeypatch.chdir(tmp_path)
    main(["chain", "-f", str(f), "--plan", "prep", "--target", "mask.zarr=staged.zarr"])
    assert "is_control" in ad.read_zarr(tmp_path / "staged.zarr").obs
    main(["chain", "-f", str(f), "--plan", "use", "--input", f"raw=[{base}, staged.zarr]"])
    split = ad.read_zarr(tmp_path / "split.zarr").obs["split"]
    assert (split[ad.read_zarr(base).obs["drug"] == "control"] == "all").all()


def test_inline_steps(base, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["chain", "--input", f"raw={base}", "then", "anndata:load", "source=raw", "fields=[[obs, drug]]",
          "then", "anndata:add_mask", "adata=adata", "use=[obs, drug]", "values=[control]", "out=[obs, c]",
          "then", "anndata:write", "adata=adata", "target=inline.zarr", "fields=[[obs, c]]"])  # fmt: skip
    assert ad.read_zarr(tmp_path / "inline.zarr").obs["c"].sum() == 20


def test_a_moved_target_stays_an_overwrite(base, tmp_path, monkeypatch):
    plan = {
        "inputs": {"raw": str(base)},
        "steps": [
            {"step": "anndata:load", "inputs": {"source": "raw"}, "fields": [["obs", "drug"]]},
            {"step": "anndata:write", "inputs": {"adata": "adata"}, "target": {"path": "w.zarr", "overwrite": True}},
        ],
    }
    (f := tmp_path / "w.yml").write_text(yaml.safe_dump(plan))
    monkeypatch.chdir(tmp_path)
    main(["chain", "-f", str(f), "--target", "w.zarr=moved.zarr"])
    main(["chain", "-f", str(f), "--target", "w.zarr=moved.zarr"])  # it exists now: the plan may overwrite it
    assert np.array_equal(ad.read_zarr(tmp_path / "moved.zarr").obs["drug"], ad.read_zarr(base).obs["drug"])


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["chain"], r"^give a chain file \(-f\) or inline steps after 'then'$"),
        (["chain", "--plan", "p", "then", "anndata:load"], r"--plan and --target choose in a chain file"),
        (["chain", "--target", "a=b", "then", "anndata:load"], r"--plan and --target choose in a chain file"),
        (["bind", "nosuch:step"], r"no step 'nosuch:step'"),
        (["bind", "anndata:add_mask", "--set", "use=[obs, drug]"], r"needs the parameters \['out'\]"),
        (["bind", "anndata:add_mask", "--set", "use"], r"--set takes KEY=VALUE, got 'use'"),
        (["chain", "then", "then", "anndata:load"], r"an empty step between 'then's"),
        (["chain", "-f", "{chain}", "then", "anndata:load"], r"give a chain file \(-f\) or inline steps .*, not both"),
        (["chain", "-f", "{chain}", "--input", "raw=x"], r"--input and --target replace one plan's"),
        (["chain", "-f", "{chain}", "--plan", "nope"], r"no plan 'nope'"),
        (["chain", "-f", "{chain}", "--plan", "prep", "--input", "zz=x"], r"plan 'prep' has no inputs \['zz'\]"),
        (["chain", "-f", "{chain}", "--plan", "prep", "--input", "raw=3"], r"--input raw takes a path or a list"),
        (["chain", "-f", "{chain}", "--plan", "prep", "--input", "raw=[]"], r"--input raw takes a path or a list"),
        (["chain", "-f", "{chain}", "--plan", "prep", "--target", "nope.zarr=x.zarr"], r"writes no target"),
        (["check", "{broken}"], r"the chain has problems:\n.*do not exist"),
    ],
)
def test_the_cli_says_what_is_wrong(argv, message, base, tmp_path):
    (broken := tmp_path / "b.yml").write_text("inputs: {raw: gone.zarr}\nsteps: []")
    files = {"chain": chain_file(base, tmp_path), "broken": broken}
    with pytest.raises(SystemExit, match=message):
        main([a.format(**files) for a in argv])


def test_annchain_uses_only_the_public_api_of_annchain_core():
    """The command line, and every step, use what annchain-core makes public: nothing under ``annchain_core._``."""
    private = []
    for path in sorted((Path(__file__).parents[1] / "src" / "annchain").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            private += [f"{path.name}: {m}" for m in modules if m.startswith("annchain_core.")
                        and any(part.startswith("_") and not part.endswith("__") for part in m.split("."))]  # fmt: skip
    assert private == []
