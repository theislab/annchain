# Fields, bases and stores

A field of an AnnData is named by a JSON list: `[obsm, pca]`, `[obs, drug]` for a column, `[layers, null]` for X.

## Fields

- A field is a JSON list `[slot, key]`: `slot` one of `obs`, `var`, `obsm`, `varm`, `obsp`, `varp`, `layers`, `uns`,
  and `key` a non-empty string, or `null` with `layers` only, meaning X. `[slot]` is every field of that slot; every
  field is `null` (`None`), for a parameter that allows it, such as `anndata:load`'s `fields`. A field is a list (a tuple in Python too); a string such as `"obsm.pca"` is refused.
- A step gets each field as its `anndata.acc` accessor: `A.X`, `A.layers["k"]`, `A.obsm["k"]`, `A.obs["c"]`,
  `A.uns["k"]`, or `A.obsm` for `[obsm]`, and annotates the parameter with those classes (`use: LayerAcc | MultiAcc |
  GraphAcc`, `mask_obs: AdRef | None`). In Python a plan can use either notation, for example
  `{"step": add_mask, "inputs": {"adata": "cells"}, "use": A.X, "out": A.obs["expressed"]}`.
- A collection input binds each member to a named object, as in `inputs: {parts: {plate1: p1, plate2: p2}}`.
  The step receives a dict of AnnData objects and reads the declared fields of each member.
- An **array element** is X, a layer, or an `obsm`, `varm`, `obsp` or `varp` entry: numpy, scipy sparse, dask, zarr
  or a sparse dataset. Every other element (`obs` and `var` columns, `uns` entries, DataFrames under `obsm`) is a
  **metadata element**.
- A mask is an `obs` or `var` field of numpy dtype `bool`. A step taking one refuses anything else, pandas' nullable
  `boolean` included; the planner does not check it.

## Working with borrowed fields

Run registered steps in a plan. Writes stay local to that run. Use `returns={"cells": None}` for the complete
result or `returns={"cells": [["obs", "expressed"]]}` for one column. Neither adds fields to the supplied AnnData.

The engine drops fields after their last use. For example, if only PCA reads a normalized layer and you
return just the projection, the layer leaves the plan after PCA. A later read of `[layers]` keeps all layers,
including X. A lazy projection can still depend on the layer's data.

Treat every input as read-only, including values nested in `uns`. Mutate private working data freely and return
the fields you want to add. For example, copy a sparse matrix before sorting its indices. In a Dask task, copy
a block before passing it to a function that modifies it in place. Other tasks can depend on the same block.

The handler guards common mistakes. It shares NumPy arrays and sparse buffers through read-only views and
copies columns that cannot be shared safely. Dask arrays have separate array objects sharing a graph. Backed
arrays can still refer to the source store. A successful assignment does not imply permission to write.

## Bases and stores

A **store** is one written by `anndata:write`; any other AnnData file, zarr or `.h5ad`, is a **base**. A written store
holds the obs and var names, so it can also be read as a base.

- `anndata:load` reads a base and the stores written for it, `[base, *stores]`, as one AnnData. Its `source` is an
  `AnnDataPaths`, which plain paths become: its handler lists each field's store and encoding from metadata, without
  reading obs or var names, and refuses a store of another shape than its base or a field in two stores. Each store is
  read with anndata-utils' `read_anndata`, the obs and var names from the base.

- Each field is read into memory, or `lazy` (a dask array), or `backed`
  (left on disk: a zarr array or a sparse dataset). `obs` and `var` columns are pandas Series.

- Only arrays in zarr files can be lazy or backed: not `obs`, `var` or `uns` fields, and nothing of an `.h5ad` file.
  A field in both `lazy` and `backed`, or in either but not in `fields`, is refused.

- `anndata:write` writes the fields it reads, with the obs and var names, to a new zarr store, as anndata writes it.
  A field may be in only one of a base's stores.

- `anndata:select` and `anndata:sort` make their output in memory: a backed or lazy field is read into memory.
  `anndata:sort` with a `target` instead streams the sorted cells into a zarr store and reads it back backed.

- A step that takes only some kinds of element refuses the others when it runs, before it computes anything.

Whole-object reads of AnnData with `.raw` are refused. Select the fields you need explicitly or remove
`.raw` from a private copy first.
