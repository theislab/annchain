"""Each folder's steps use only what ``_utils`` shares, and only their own library: scanpy's steps run without
squidpy's, and the AnnData steps without either."""

import ast
from pathlib import Path

import annchain

PACKAGE = Path(annchain.__file__).parent
LIBRARIES = {"scanpy": "scanpy", "sklearn": "scanpy", "squidpy": "squidpy"}  # library -> the folder that may use it


def imports(folder: str):
    for f in (PACKAGE / folder).glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                yield from ((f.name, a.name.split(".")) for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:  # relative imports are refused by ruff (TID252)
                yield f.name, node.module.split(".")


def test_a_folder_imports_only_utils_and_its_own_library():
    found = set()
    for folder in ("anndata", "scanpy", "squidpy", "_utils"):
        for name, parts in imports(folder):
            other_folder = parts[0] == "annchain" and len(parts) > 1 and parts[1] not in (folder, "_utils")
            other_library = LIBRARIES.get(parts[0], folder) != folder
            if other_folder or other_library:
                found.add((f"{folder}/{name}", ".".join(parts)))
    assert not found


def test_the_old_import_name_warns_and_gives_the_same_steps():
    import sys

    import pytest

    sys.modules.pop("annchain_anndata", None)
    with pytest.warns(FutureWarning, match=r"import annchain"):
        import annchain_anndata
    assert annchain_anndata.add_pca is annchain.add_pca
