# annchain-anndata

AnnData for [annchain](https://github.com/theislab/annchain): the `anndata:anndata` type and its fields, and steps
registered through the `annchain.steps` entry points.

- `anndata:load` reads fields of a base (zarr or `.h5ad`) and the stores written for it; each field into memory,
  `lazy` (dask) or `backed` (left on disk). `anndata:write` writes fields as a new store.
- `anndata:select`, `anndata:sort`, `anndata:materialize`, `anndata:add_materialized`
- `anndata:add_split_labels`, `anndata:add_mask`
- `anndata:add_normalized` and `anndata:add_pca` (scanpy), `anndata:add_zscore` (scikit-learn), `anndata:add_whitening`
  (numpy)

A field is `anndata.acc`'s JSON list: `[obsm, pca]`, `[layers, null]` for X, `[obsm]` for every obsm field.

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null], [var, shared]], lazy: [[layers, null]]}
  - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_var: [var, shared], out: [obsm, pca]}
  - {step: "anndata:write", inputs: {adata: adata}, target: pca.zarr, fields: [[obsm, pca], [varm, pca], [uns, pca]]}
```

A later plan reads `[cells.zarr, pca.zarr]` as one AnnData.

## Load and write

- `anndata:load` reads a **base** (zarr or `.h5ad`) and the **stores** written for it, `[base, *stores]`, as one
  AnnData. `fields` (default: all) picks what is read. Each field is read into memory, or `lazy` (a dask array from
  `anndata.experimental.read_elem_lazy`), or `backed` (left on disk: a zarr array or a sparse dataset).
- The form follows from the field's encoding in the store, so the planner checks it against each reader before
  anything runs:

  | encoding    | in memory              | `lazy`                     | `backed`               |
  | ----------- | ---------------------- | -------------------------- | ---------------------- |
  | array       | `annchain:numpy`       | `annchain:dask-numpy`      | `annchain:zarr-array`  |
  | csr_matrix  | `annchain:scipy-csr`   | `annchain:dask-scipy-csr`  | `anndata:csr-dataset`  |
  | csc_matrix  | `annchain:scipy-csc`   | `annchain:dask-scipy-csc`  | `anndata:csc-dataset`  |

- Only arrays of zarr stores can be lazy or backed: not `obs`, `var` or `uns` fields, and nothing of an `.h5ad` file.
  A field in both `lazy` and `backed`, or in either but not in `fields`, is refused.
- `anndata:write` writes the fields it reads, with the obs and var names, to a new zarr store. Its attrs record a hash
  of the obs and var names (`annchain: {base: ...}`), so a load combines it only with the base it was written for.
  A field may be in only one of a base's stores.

Each implementation is named after the library it calls. Another package can add one under its own prefix, for
example `implementation(add_pca, name="rapids:gpu", ...)`, and a plan selects it with `impl:`.

```bash
pip install "annchain-anndata @ git+https://github.com/theislab/annchain-anndata.git"
```
