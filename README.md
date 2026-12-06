# annchain-anndata

Analysis steps on AnnData for [annchain](https://github.com/theislab/annchain), registered through the
`annchain.steps` entry points. The AnnData type and `anndata:load`, `anndata:write`, `anndata:select`, `anndata:sort`
and `anndata:concat` are in annchain itself (`annchain.anndata`).

- `anndata:materialize`, `anndata:add_materialized`
- `anndata:add_split_labels`, `anndata:add_mask`
- `anndata:add_normalized` and `anndata:add_pca` (scanpy), `anndata:add_zscore` (scikit-learn), `anndata:add_whitening`
  (numpy)

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null], [var, shared]], lazy: [[layers, null]]}
  - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_var: [var, shared], out: [obsm, pca]}
  - {step: "anndata:write", inputs: {adata: adata}, target: pca.zarr, fields: [[obsm, pca], [varm, pca], [uns, pca]]}
```

A later plan reads `[cells.zarr, pca.zarr]` as one AnnData.

Each implementation is named after the library it calls. Another package can add one under its own prefix, for
example `implementation(add_pca, name="rapids:gpu", ...)`, and a plan selects it with `impl:`.

```bash
pip install "annchain-anndata @ git+https://github.com/theislab/annchain-anndata.git"
```
