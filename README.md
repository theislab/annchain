# annchain-extra

AnnData for [annchain](https://github.com/theislab/annchain), registered through the `annchain.types` and
`annchain.steps` entry points: the `anndata:anndata` type (fields are JSON lists, `[obsm, pca]`, `[layers, null]` for
X) and these steps. Load and write rules: annchain's
[AnnData page](https://annchain.readthedocs.io/en/latest/anndata.html).

- `anndata:load` and `anndata:write`, each with an `anndata` and a `zarrs` implementation (the
  [zarrs](https://github.com/zarrs/zarrs-python) codec pipeline); a plan names one (`impl: anndata` or `impl: zarrs`).
- `anndata:select`, `anndata:sort`, `anndata:concat`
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
