# annchain-anndata

AnnData for [annchain](https://github.com/theislab/annchain): the `anndata:anndata` type and the steps below, registered
through the `annchain.types` and `annchain.steps` entry points. A field of an AnnData is named by a JSON list:
`[obsm, pca]`, `[obs, drug]` for a column, `[layers, null]` for X; see [fields](#fields) and
[bases and stores](#bases-and-stores).

```bash
pip install "annchain-anndata[scanpy]"
```

It was released as `annchain-extra` 0.1.0 before it was renamed. The `scanpy` extra adds scanpy and scikit-learn, for
`add_normalized`, `add_pca` and `add_zscore`; the `squidpy` extra adds squidpy, for `squidpy:add_spatial_neighbors_knn`,
`_radius` and `_delaunay`.

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, null], [var, shared]], lazy: [[layers, null]]}
  - {step: "anndata:add_pca", inputs: {adata: adata}, use: [layers, null], mask_var: [var, shared], out: [obsm, pca]}
  - {step: "anndata:write", inputs: {adata: adata}, target: pca.zarr, fields: [[obsm, pca], [varm, pca], [uns, pca]]}
```

A later plan reads `[cells.zarr, pca.zarr]` as one AnnData.

## Fields

- A field is a JSON list `[slot, key]`: `slot` one of `obs`, `var`, `obsm`, `varm`, `obsp`, `varp`, `layers`, `uns`,
  and `key` a non-empty string, or `null` with `layers` only, meaning X. `[slot]` is every field of that slot, and `[]`
  the whole AnnData. A field is a list (a tuple in Python too); a string such as `"obsm.pca"` is refused.
- In Python, a field may also be an `anndata.acc` reference to one field: `A.X`, `A.layers["k"]`, `A.obsm["k"]`,
  `A.obs["c"]` or `A.uns["k"]`, as in `add_mask(adata, use=A.X, out=A.obs["expressed"])`. A plan holds it as its JSON
  list.
- `anndata:list` and `anndata:dict` are lists and dicts of AnnData; a field such as `[obsm, pca]` on one is that field
  of every member.
- An **array element** is X, a layer, or an `obsm`, `varm`, `obsp` or `varp` entry: numpy, scipy sparse, dask, zarr
  or a sparse dataset. Every other element (`obs` and `var` columns, `uns` entries, DataFrames under `obsm`) is a
  **metadata element**.
- A mask is an `obs` or `var` field of numpy dtype `bool`. A step taking one refuses anything else, pandas' nullable
  `boolean` included; the planner does not check it.

## Bases and stores

A **store** is one written by `anndata:write`; any other AnnData file, zarr or `.h5ad`, is a **base**. A written store
holds the obs and var names, so it can also be read as a base.

- `anndata:load` reads a base and the stores written for it, `[base, *stores]`, as one AnnData. Its `source` is an
  `AnnDataPaths`, which plain paths become: its handler lists each field's store and encoding from metadata, without
  reading obs or var names, and refuses a store of another shape than its base or a field in two stores.

- Each field is read into memory, or `lazy` (a dask array from `anndata.experimental.read_elem_lazy`), or `backed`
  (left on disk: a zarr array or a sparse dataset). `obs` and `var` columns are pandas Series.

- Only arrays in zarr files can be lazy or backed: not `obs`, `var` or `uns` fields, and nothing of an `.h5ad` file.
  A field in both `lazy` and `backed`, or in either but not in `fields`, is refused.

- `anndata:write` writes the fields it reads, with the obs and var names, to a new zarr store, as anndata writes it.
  A field may be in only one of a base's stores.

- `anndata:select` and `anndata:sort` make their output in memory: a backed or lazy field is read into memory.
  `anndata:sort` with a `target` instead streams the sorted cells into a zarr store and reads it back backed.

- A step that takes only some kinds of element refuses the others with its `check`: before anything runs for an
  in-memory input, and otherwise just before the step runs.

- `memory_size(source, fields, lazy=, backed=)` gives the bytes such a load reads into memory, from metadata only, so a
  project can decide before anything runs, e.g. to give `anndata:sort` a `target` above a limit.

## Steps

In Python each step is a function of `annchain_anndata` with the same name: `annchain_anndata.add_pca` is
`anndata:add_pca`. Its data inputs come first; the parameters below are keyword arguments. A parameter without a
default is required. `annchain bind STEP --set KEY=VALUE ...` shows what a step reads and writes with given parameters.

### Load and write

`anndata:load`: input `source`, the paths `[base, *stores]`; new output `adata`.

- `fields` (default `[[]]`, every field): the fields to read.
- `lazy` (default `[]`): fields read as dask arrays.
- `backed` (default `[]`): fields left on disk, as a zarr array or an AnnData sparse dataset.

A store is checked against its base by shape only, from metadata, when the plan is checked; a store of the same cells
in another order is not detected.

Only arrays in zarr stores can be lazy or backed.

`anndata:write`: input `adata`.

- `target`: the zarr store to write; it must not exist, and it is not an `.h5ad` file.
- `fields` (default `[[]]`, every field): the fields to write, with the obs and var names.

### Reshape

`anndata:select`: input `adata`; new output `selected`, in memory.

- `axis` (default `obs`): `obs` selects rows, `var` columns.
- `names` (default none): the names to keep, in this order, after `rename`.
- `mask` (default none): a boolean field of `axis` that picks what to keep. Give `names` or `mask`, not both; with
  neither, everything is kept.
- `rename` (default none): `{old: new}` names, applied before selecting.

`anndata:sort`: input `adata`; new output `sorted`, in memory, or backed from `target`.

- `by`: columns of one axis, such as `[[obs, batch], [obs, time]]`: obs columns order the cells, var columns the
  features. Ties keep their input order; categorical columns sort in category order, missing values last.
- `mask` (default none): a boolean column of the same axis; only its true rows (columns) are kept, as `anndata:select`
  then `anndata:sort` would.
- `target` (default none): a new zarr store, for data larger than memory; `by` are then obs columns. Only obs is
  sorted in memory: X, the layers and obsm, in memory or backed (dense or CSR), are written into the store with zarrs'
  codec pipeline `block_rows` rows at a time. A backed field is read a block of rows at a time, so it is never in
  memory whole. obsp, which must be in memory, is permuted in memory. The output is the store loaded with its arrays
  backed. Lazy X, layers and obsm are refused: load them backed.
- `block_rows` (default 65536): with a `target`, the cells copied, and the rows of a backed field read, at a time. A
  dense block takes `block_rows` × columns × item size bytes, once per dask thread.

`anndata:concat`: input `parts`, a dict of AnnData; new output `adata`.

- `label` (default `part`): the obs column naming each row's member.
- `join` (default `inner`): `inner` keeps what every member has, `outer` everything.
- `index_unique` (default none): a separator joining a row's name and its member's key. Without it, names repeated
  across members are refused.
- Members' arrays are in memory or lazy; backed members are refused.

`anndata:add_materialized`: input `adata`.

- `use`: a lazy or backed field.
- `out`: the new array field.

### Labels and masks

`anndata:add_split_labels`: input `adata`. Writes `train`, `val`, `test` or `all` per row into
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

`anndata:add_mask`: input `adata`.

- `use`: an obs or var column; without `values`, X, a layer, or an obsm or obsp field (varm or varp for a var `out`),
  in memory, lazy, or backed dense or CSR (read `block_rows` rows at a time).
- `values` (default none): a list of values; the mask is true where `use` is one of them. Without it, the mask is
  true where the row (column) of `use` has a non-zero entry.
- `out`: the boolean column to write, on the same axis as `use`.
- `block_rows` (default 65536): rows of a backed `use` read at a time.

### Analysis

`anndata:add_normalized`: input `adata`.

- `use`, `out`: the field to read, in memory, and the one to write.
- `target_sum` (default `10000`): the total each row is scaled to.
- `log1p` (default `true`): take `log1p` afterwards.

`anndata:add_pca`: input `adata`. Fits on the `mask_obs` rows and projects every row.

- `use`: X or a layer.
- `out`: an obsm field for the projection; the loadings go to `[varm, key]` and the mean and variance ratio to
  `[uns, key]`, `key` being `out`'s.
- `n_comps` (default `50`): the number of components, capped by the number of fitted rows and of `mask_var` columns.
- `mask_var` (default none): a boolean var column; fit on these columns only.
- `mask_obs` (default none): a boolean obs column; fit on these rows only.

`anndata:add_zscore`: input `adata`.

- `use`: the field to scale, in memory.
- `out`: a layers or obsm field; the mean and std go to `[uns, key]`.
- `mask_obs` (default none): a boolean obs column; fit on these rows only.

`anndata:add_whitening`: input `adata`.

- `use`: the field to whiten, in memory.
- `out`: a layers or obsm field; the method, mean, matrix and its inverse go to `[uns, key]`.
- `method` (default `zca`): `zca`, `pca` or `cholesky`.
- `mask_obs` (default none): a boolean obs column; fit on these rows only.
- `epsilon` (default `1e-8`): added to the covariance's diagonal.

### Spatial (`squidpy` extra)

`squidpy:add_spatial_neighbors_knn`, `squidpy:add_spatial_neighbors_radius` and
`squidpy:add_spatial_neighbors_delaunay`: input `adata`. Each calls squidpy’s
`spatial_neighbors_knn`, `_radius` and `_delaunay`. Each writes `[obsp, {key}_connectivities]` and
`[obsp, {key}_distances]`.

- `use`: the obsm field of coordinates, dense (numpy, zarr or dask of numpy blocks).
- `key` (default `spatial`).
- `library` (default `[]`): obs columns, each once; neighbours never cross their values (one graph per combination).
- `mask_obs` (default none): a boolean obs column; only these rows are connected. Rows outside it, or with a `library`
  value missing, get no neighbours. With no row to connect the graphs are empty.
- `n_neighs` (kNN, default `6`): the nearest neighbours to connect; each library needs more cells than that.
- `radius` (radius, required; Delaunay, default none): a positive number; connect every neighbour within it; for
  Delaunay, drop longer edges.
- Delaunay needs, in each library, cells that span the coordinates' dimensions (in 2D, not all on a line).
