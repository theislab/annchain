# annchain-anndata

AnnData steps for [annchain](https://github.com/theislab/annchain), registered through the `annchain.steps` entry
points:

- `annchain:select`, `annchain:sort`, `annchain:materialize`, `annchain:add_materialized`, `annchain:load_anndata`
- `annchain:add_split_labels`, `annchain:add_mask`
- `scanpy:add_normalized`, `scanpy:add_pca` (scanpy), `scanpy:add_zscore` (scikit-learn), `scanpy:add_whitening`
  (numpy)

Each step's own implementation is named after the library it calls. Another package can add a backend as a named
alternative, for example `implementation(add_pca, name="rapids:gpu", ...)`, and a plan selects it with `impl:`.

```bash
pip install "annchain-anndata @ git+https://github.com/theislab/annchain-anndata.git"
```
