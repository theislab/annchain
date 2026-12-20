from importlib.metadata import entry_points
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import yaml

main = entry_points(group="console_scripts")["annchain"].load()  # the command as installed


def chain_file(base: Path, folder: Path) -> Path:
    """Two plans: `prep` labels the controls into a store; `use` reads the dataset and that store as one AnnData."""
    load = lambda fields: {"step": "anndata:load", "inputs": {"source": "raw"}, "fields": fields}
    plans = {
        "prep": {
            "inputs": {"raw": str(base)},
            "steps": [
                load([["obs", "drug"]]),
                {
                    "step": "anndata:split_labels",
                    "inputs": {"adata": "adata"},
                    "out": ["obs", "held"],
                    "group_by": [["obs", "drug"]],
                    "test": ["control"],
                },  # fmt: skip
                {
                    "step": "anndata:write",
                    "inputs": {"adata": "adata"},
                    "target": "mask.zarr",
                    "fields": [["obs", "held"]],
                },  # fmt: skip
            ],
        },
        "use": {
            "inputs": {"raw": [str(base), "mask.zarr"]},
            "steps": [
                load([["obs", "drug"], ["obs", "held"]]),
                {"step": "anndata:sort", "inputs": {"adata": "adata"}, "by": [["obs", "held"]]},
                {
                    "step": "anndata:write",
                    "inputs": {"adata": "sorted"},
                    "target": "split.zarr",
                    "fields": [["obs", "drug"]],
                },  # fmt: skip
            ],
        },
    }
    (f := folder / "chain.yml").write_text(yaml.safe_dump({"plans": plans}, sort_keys=False))
    return f


def test_list_bind_and_check(base, tmp_path, capsys):
    main(["list"])
    main(
        [
            "bind",
            "anndata:split_labels",
            "--set",
            "group_by=[[obs, drug]]",
            "--set",
            "test=[control]",
            "--set",
            "out=[obs, m]",
        ]
    )
    main(["check", str(chain_file(base, tmp_path))])
    shown = capsys.readouterr().out
    assert "anndata:split_labels" in shown.splitlines()  # list
    assert '"step": "anndata:split_labels"' in shown and '"out": [\n' in shown  # bind, as JSON
    assert '{"plan": "prep", "step": "anndata:load"' in shown  # check: what each step reads and writes


def test_one_plan_at_a_time_with_staged_paths(base, tmp_path, monkeypatch):
    f = chain_file(base, tmp_path)
    monkeypatch.chdir(tmp_path)
    main(["chain", "-f", str(f), "--plan", "prep", "--target", "mask.zarr=staged.zarr"])
    assert "held" in ad.read_zarr(tmp_path / "staged.zarr").obs
    main(["chain", "-f", str(f), "--plan", "use", "--input", f"raw=[{base}, staged.zarr]"])
    drug = ad.read_zarr(tmp_path / "split.zarr").obs["drug"]
    assert (drug.iloc[-20:] == "control").all() and (drug.iloc[:-20] != "control").all()  # held out: test, after train


def test_inline_steps(base, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["chain", "--input", f"raw={base}", "then", "anndata:load", "source=raw", "fields=[[obs, drug]]",
          "then", "anndata:split_labels", "adata=adata", "group_by=[[obs, drug]]", "test=[control]", "out=[obs, c]",
          "then", "anndata:write", "adata=adata", "target=inline.zarr", "fields=[[obs, c]]"])  # fmt: skip
    assert (ad.read_zarr(tmp_path / "inline.zarr").obs["c"] == "test").sum() == 20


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
        (["bind", "anndata:split_labels", "--set", "test=[control]"], r"needs the parameters \['out'\]"),
        (["bind", "anndata:split_labels", "--set", "test"], r"--set takes KEY=VALUE, got 'test'"),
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


@pytest.mark.parametrize("command", ["check", "chain", "inline"])
def test_preflight_refuses_a_backed_input_before_any_step(base, tmp_path, command):
    target = tmp_path / "out.zarr"
    if command == "inline":
        args = ["chain", "--input", f"raw={base}", "then", "anndata:load", "source=raw", "backed=[[layers, null]]",
                "then", "anndata:write", "adata=adata", f"target={target}",
                "then", "scanpy:log1p", "adata=adata", "use=[layers, null]", "out=[layers, log]"]  # fmt: skip
    else:
        steps = [
            {"step": "anndata:load", "inputs": {"source": "raw"}, "backed": [["layers", None]]},
            {"step": "anndata:write", "inputs": {"adata": "adata"}, "target": str(target)},
            {"step": "scanpy:log1p", "inputs": {"adata": "adata"}, "use": ["layers", None], "out": ["layers", "log"]},
        ]
        path = tmp_path / "plan.yml"
        path.write_text(yaml.safe_dump({"inputs": {"raw": str(base)}, "steps": steps}))
        args = ["check", str(path)] if command == "check" else ["chain", "-f", str(path)]
    with pytest.raises(SystemExit, match="scanpy:log1p.*backed.*anndata:load"):
        main(args)
    assert not target.exists()
