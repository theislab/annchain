# annchain-extra

Analysis steps on AnnData for [annchain](https://github.com/theislab/annchain), and `zarrs` implementations of
`anndata:load` and `anndata:write`, registered through the `annchain.steps` entry points. The AnnData type and
`anndata:load`, `anndata:write`, `anndata:select`, `anndata:sort` and `anndata:concat` are in annchain itself
(`annchain.anndata`).

- `zarrs` implementations of `anndata:load` and `anndata:write`: annchain's own, reading and writing with the
  [zarrs](https://github.com/zarrs/zarrs-python) codec pipeline. With this package installed, a plan names the one it
  wants (`impl: zarrs` or `impl: anndata`).
- `anndata:materialize`, `anndata:add_materialized`
- `anndata:add_split_labels`, `anndata:add_mask`
- `anndata:add_normalized` and `anndata:add_pca` (scanpy), `anndata:add_zscore` (scikit-learn), `anndata:add_whitening`
  (numpy)

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", impl: zarrs, inputs: {source: cells}, fields: [[layers, null], [var, shared]], lazy: [[layers, null]]}
  - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_var: [var, shared], out: [obsm, pca]}
  - {step: "anndata:write", impl: zarrs, inputs: {adata: adata}, target: pca.zarr, fields: [[obsm, pca], [varm, pca], [uns, pca]]}
```

A later plan reads `[cells.zarr, pca.zarr]` as one AnnData.

Each implementation is named after the library it calls. Another package can add one under its own prefix, for
example `implementation(add_pca, name="rapids:gpu", ...)`, and a plan selects it with `impl:`.

```bash
pip install "annchain-extra @ git+https://github.com/theislab/annchain-extra.git"
```
