# annchain-extra

AnnData for [annchain](https://github.com/theislab/annchain): the `anndata:anndata` type and the steps below, registered
through the `annchain.types` and `annchain.steps` entry points. A field of an AnnData is named by a JSON list:
`[obsm, pca]`, `[obs, drug]` for a column, `[layers, null]` for X; see [fields](#fields) and
[bases and stores](#bases-and-stores).

```bash
pip install git+https://github.com/theislab/annchain.git "annchain-extra[scanpy] @ git+https://github.com/theislab/annchain-extra.git"
```

Install annchain from GitHub in the same command: alone, annchain-extra takes the older `annchain` 0.1.0 from PyPI.
The `scanpy` extra adds scanpy and scikit-learn, for `add_normalized`, `add_pca` and `add_zscore`.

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

## Fields

- A field is a JSON list `[slot, key]`: `slot` one of `obs`, `var`, `obsm`, `varm`, `obsp`, `varp`, `layers`, `uns`,
  and `key` a non-empty string, or `null` with `layers` only, meaning X. `[slot]` is every field of that slot, and `[]`
  the whole AnnData. A field is a list (a tuple in Python too); a string such as `"obsm.pca"` or an `anndata.acc`
  reference is refused.
- `anndata:list` and `anndata:dict` are lists and dicts of AnnData; a field such as `[obsm, pca]` on one is that field
  of every member.
- An **array element** is X, a layer, or an `obsm`, `varm`, `obsp` or `varp` entry: numpy, scipy sparse, dask, zarr
  or a sparse dataset. Every other element (`obs` and `var` columns, `uns` entries, DataFrames under `obsm`) is a
  **metadata element**.
- A mask is an `obs` or `var` field of numpy dtype `bool`. A step taking one refuses anything else, pandas' nullable
  `boolean` included; the planner does not check it.
- The forms `anndata:csr-dataset` and `anndata:csc-dataset` are anndata's backed sparse datasets, and
  `anndata:series` and `anndata:dataframe` pandas columns and frames.

## Bases and stores

A **store** is one written by `anndata:write`; any other AnnData file, zarr or `.h5ad`, is a **base**. A written store
holds the obs and var names, so it can also be read as a base.

- `anndata:load` reads a base and the stores written for it, `[base, *stores]`, as one AnnData. Its `source` is an
  `AnnDataPaths`, which plain paths become: its handler lists each field's store and encoding from metadata, without
  reading obs or var names, and refuses a store of another shape than its base or a field in two stores.
- Each field is read into memory, or `lazy` (a dask array from `anndata.experimental.read_elem_lazy`), or `backed`
  (left on disk: a zarr array or a sparse dataset). The form follows from the field's encoding, so the planner checks
  it against each reader before anything runs:

  | encoding   | in memory            | `lazy`                    | `backed`              |
  | ---------- | -------------------- | ------------------------- | --------------------- |
  | array      | `annchain:numpy`     | `annchain:dask-numpy`     | `annchain:zarr-array` |
  | csr_matrix | `annchain:scipy-csr` | `annchain:dask-scipy-csr` | `anndata:csr-dataset` |
  | csc_matrix | `annchain:scipy-csc` | `annchain:dask-scipy-csc` | `anndata:csc-dataset` |

  `obs` and `var` columns are `anndata:series`.
- Only arrays in zarr files can be lazy or backed: not `obs`, `var` or `uns` fields, and nothing of an `.h5ad` file.
  A field in both `lazy` and `backed`, or in either but not in `fields`, is refused.
- `anndata:write` writes the fields it reads, with the obs and var names, to a new zarr store. Its attrs record a hash
  of the obs and var names (`annchain: {base: ...}`), so a load combines it only with the base it was written for.
  A field may be in only one of a base's stores.
- `anndata:select` and `anndata:sort` make their output in memory: a backed or lazy field is read into memory, and the
  planner knows its form.

## Steps

In Python each step is a function of `annchain_extra` with the same name: `annchain_extra.add_pca` is
`anndata:add_pca`. Its data inputs come first; the parameters below are keyword arguments. A parameter without a
default is required. `annchain decl STEP --set KEY=VALUE ...` shows what a step reads and writes with given parameters.

### Load and write

`anndata:load`: input `source`, the paths `[base, *stores]`; new output `adata`. Implementation `anndata`.

- `fields` (default `[[]]`, every field): the fields to read.
- `lazy` (default `[]`): fields read as dask arrays.
- `backed` (default `[]`): fields left on disk, as a zarr array or an AnnData sparse dataset.
- `check_names` (default `true`): refuse a store written for other obs or var names than its base's, such as the
  same cells in another order. The load reads the base's names anyway; this costs a hash of them. Checking a plan
  compares only shapes, from metadata.

Only arrays in zarr stores can be lazy or backed.

`anndata:write`: input `adata`. Implementation `anndata`.

- `target`: the zarr store to write; it must not exist, and it is not an `.h5ad` file.
- `fields` (default `[[]]`, every field): the fields to write, with the obs and var names.

### Reshape

`anndata:select`: input `adata`; new output `selected`, in memory. Implementation `anndata`.

- `axis` (default `obs`): `obs` selects rows, `var` columns.
- `names` (default none): the names to keep, in this order.
- `mask` (default none): a boolean field of `axis` that picks what to keep. Give `names` or `mask`, not both; with
  neither, everything is kept.
- `rename` (default none): `{old: new}` names, applied after selecting.

`anndata:sort`: input `adata`; new output `sorted`, in memory. Implementation `pandas`.

- `by`: columns of one axis, such as `[[obs, batch], [obs, time]]`: obs columns order the cells, var columns the
  features. Ties keep their input order.

`anndata:concat`: input `parts`, a dict of AnnData; new output `adata`. Implementation `anndata`.

- `label` (default `part`): the obs column naming each row's member.
- `join` (default `inner`): `inner` keeps what every member has, `outer` everything.
- `index_unique` (default none): a separator joining a row's name and its member's key. Without it, names repeated
  across members are refused.

`anndata:materialize`: input `adata`; new output `materialized`, the whole object in memory. No parameters.
Implementation `anndata`.

`anndata:add_materialized`: input `adata`. Implementation `anndata`.

- `use`: a lazy or backed field.
- `out`: the new array field.
- `form`: `annchain:numpy`, `annchain:scipy-csr` or `annchain:scipy-csc`, matching `use`'s layout.

### Labels and masks

`anndata:add_split_labels`: input `adata`. Implementation `numpy`. Writes `train`, `val`, `test` or `all` per row into
an obs column (whose categories also include `none`).

- `out`: the obs column to write.
- `group_by` (default `[]`): obs columns, such as `[[obs, drug]]`, whose values (or combinations of values, `"a|b"`)
  are held out whole.
  Without it, rows are drawn at random.
- `shared` (default none): an obs mask, such as `[obs, is_control]`; rows where it is true get `all`, usable by every
  split. Make it with `anndata:add_mask`.
- `test`, `val` (default `[]`): the groups to hold out. When either is given, the fractions are not used.
- `test_frac` (default `0.2`), `val_frac` (default `0.1`): fractions of groups (or rows) drawn at random.
- `seed` (default `0`): the random seed.

`anndata:add_mask`: input `adata`. Implementation `numpy`.

- `use`: an obs or var column.
- `values`: a list of values; the mask is true where `use` is one of them.
- `out`: the boolean column to write, on the same axis.

### Analysis

`anndata:add_normalized`: input `adata`. Implementation `scanpy`.

- `use`, `out`: the field to read and the one to write.
- `target_sum` (default `10000`): the total each row is scaled to.
- `log1p` (default `true`): take `log1p` afterwards.

`anndata:add_pca`: input `adata`. Implementation `scanpy`. Fits on the `mask_obs` rows and projects every row.

- `use`: X or a layer.
- `out`: an obsm field for the projection; the loadings go to `[varm, key]` and the mean and variance ratio to
  `[uns, key]`, `key` being `out`'s.
- `n_comps` (default `50`): the number of components, capped by the number of fitted rows and of `mask_var` columns.
- `mask_var` (default none): a boolean var column; fit on these columns only.
- `mask_obs` (default none): a boolean obs column; fit on these rows only.

`anndata:add_zscore`: input `adata`. Implementation `sklearn`.

- `use`: the field to scale.
- `out`: a layers or obsm field; the mean and std go to `[uns, key]`.
- `mask_obs` (default none): a boolean obs column; fit on these rows only.

`anndata:add_whitening`: input `adata`. Implementation `numpy`.

- `use`: the field to whiten.
- `out`: a layers or obsm field; the method, mean, matrix and its inverse go to `[uns, key]`.
- `method` (default `zca`): `zca`, `pca` or `cholesky`.
- `mask_obs` (default none): a boolean obs column; fit on these rows only.
- `epsilon` (default `1e-8`): added to the covariance's diagonal.
