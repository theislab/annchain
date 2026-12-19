import sys

import pytest

import annchain


def test_the_old_import_name_warns_and_gives_the_same_steps():
    sys.modules.pop("annchain_anndata", None)
    with pytest.warns(FutureWarning, match=r"import annchain"):
        import annchain_anndata
    assert annchain_anndata.add_pca is annchain.add_pca
