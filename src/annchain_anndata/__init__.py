"""The old import name of ``annchain``: it warns, and goes away in a later release."""

import warnings

warnings.warn("annchain_anndata is now imported as annchain: use `import annchain`", FutureWarning, stacklevel=2)

from annchain import *  # noqa: E402, F403
from annchain import __all__ as __all__  # noqa: E402
