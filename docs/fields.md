# Fields, bases and stores

A field of an AnnData is named by a JSON list: `[obsm, pca]`, `[obs, drug]` for a column, `[layers, null]` for X.

## Fields

- A field is a JSON list `[slot, key]`: `slot` one of `obs`, `var`, `obsm`, `varm`, `obsp`, `varp`, `layers`, `uns`,
  and `key` a non-empty string, or `null` with `layers` only, meaning X. `[slot]` is every field of that slot; every
  field is `null` (`None`), for a parameter that allows it, such as `anndata:load`'s `fields`. A field is a list (a tuple in Python too); a string such as `"obsm.pca"` is refused.
- A step gets each field as its `anndata.acc` accessor: `A.X`, `A.layers["k"]`, `A.obsm["k"]`, `A.obs["c"]`,
  `A.uns["k"]`, or `A.obsm` for `[obsm]`, and annotates the parameter with those classes (`use: LayerAcc | MultiAcc |
  GraphAcc`, `mask_obs: AdRef | None`). In Python a plan can use either notation, for example
  `{"step": pca, "inputs": {"adata": "cells"}, "use": A.X, "out": A.obsm["pca"]}`.
- A collection input binds each member to a named object, as in `inputs: {parts: {plate1: p1, plate2: p2}}`.
  The step receives a dict of AnnData objects and reads the declared fields of each member.
- An **array element** is X, a layer, or an `obsm`, `varm`, `obsp` or `varp` entry: numpy, scipy sparse, dask, zarr
  or a sparse dataset. Every other element (`obs` and `var` columns, `uns` entries, DataFrames under `obsm`) is a
  **metadata element**.
- A mask is an `obs` or `var` field of numpy dtype `bool`. A step taking one refuses anything else, pandas' nullable
  `boolean` included; the planner does not check it.

## Checking representations before a run

`annchain check` and `annchain chain` run preflight automatically, including for inline steps. In Python, pass
`preflight=annchain.preflight` to `Plan.check`, `Plan.run`, `Chain.check` or `Chain.run`. A plan editor can
call `plan.check(preflight=annchain.preflight)` and display `PlanError` without executing any steps.

Preflight follows array fields from a load or a supplied AnnData to the steps that read them.
It distinguishes `memory` (NumPy or SciPy sparse), `lazy` (Dask) and `backed` (on disk). For example,
`select_fields` preserves these representations while `select` brings arrays into memory.
A sort into a Zarr target returns known numeric arrays backed. Uncertain encodings are checked at runtime.

Plugins can use `@step` without `@representations`. Preflight skips representation checks on their
inputs and treats their writes and new outputs as unknown. Untouched fields keep their known
representations. For example, if a plugin forwards a backed X to a new layer, `scanpy:log1p`
rejects that layer at runtime. Preflight still catches `scanpy:log1p` reading backed X directly.

Step authors can declare what an array parameter accepts and what a write produces.

```python
import anndata as ad
import dask.array as da
import numpy as np
from annchain import SameRepresentationAs, representations
from annchain_core import step
from anndata.acc import LayerAcc
from scipy.sparse import issparse


@representations(accepts={"use": {"memory", "lazy"}}, produces={"out": SameRepresentationAs("use")})
@step("example:double", reads={"adata": ["use"]}, writes={"adata": ["out"]})
def double(adata: ad.AnnData, *, use: LayerAcc, out: LayerAcc):
    x = adata[use]
    if not isinstance(x, (np.ndarray, da.Array)) and not issparse(x):
        raise TypeError("double requires an in-memory or Dask array")
    return {"out": x * 2}
```

Plugin declarations apply only to individual array fields. `accepts` names parameters in `reads`.
A list checks each named array for every member of a collection. `produces` names a write parameter
or a new output, using distinct names for each. A new output’s mode applies only to arrays listed
individually in its field declaration. Whole-slot writes stay unknown. A step can still declare
the mode of a specific field it writes in that slot. Declaring a mode for a list of writes promises
that every named field is an array. Use a separate parameter for metadata.

`SameRepresentationAs("use")` follows a single field read from one input. Both `scanpy:normalize_total`
and `scanpy:log1p` use this rule. They accept NumPy or SciPy arrays in memory or as Dask blocks.
Lazy input gives lazy float32 output. If the source representation is unknown, the result stays
unknown. The declaration says nothing about shared storage or permission to mutate the input.

Preflight rejects only known conflicts. It skips whole-object and whole-slot reads and avoids inspecting
views or backed AnnData objects that could load data. An output’s default array representation doesn’t
apply to `obsm` or `varm` entries because they can be DataFrames. Each step must still check its inputs
at runtime, including representation, dtype, sparsity and chunk requirements.

## Working with borrowed fields

Run registered steps in a plan. Writes stay local to that run. Use `returns={"cells": None}` for the complete
result or `returns={"cells": [["obs", "expressed"]]}` for one column. Neither adds fields to the supplied AnnData.

A step gets a private AnnData with the selected fields, `obs_names` and `var_names`. Adding, deleting or
replacing fields there stays local. Only declared writes and outputs that the step returns reach the plan.
For example, assigning `adata.X = adata.X * 2` replaces X locally. `adata.X *= 2` can mutate borrowed data
and is forbidden. Preserve both axes and their order. To subset or reorder an axis, return a new AnnData
as `anndata:select` and `anndata:sort` do.

`anndata:select_fields` receives the fields named by `keep`, removes any fields named by `drop` from its
private AnnData and returns that object. If a step returns multiple AnnData outputs, each needs its own
container. They can share array storage.

### Can I reuse X as a layer without copying it?

Yes. Returning `{"out": adata[use]}` with `use=A.X` and `out=A.layers["counts"]` can share the caller’s X.
A read of `[layers]` keeps all layers, including X. Even if the engine later
[drops X](https://github.com/theislab/annchain-core/blob/main/docs/spec.md#execution-state-and-memory),
the layer can keep its buffers alive. Copy the layer before changing its data.

### What can share storage?

- NumPy arrays and SciPy sparse buffers normally share storage through read-only views. Copy a sparse matrix
  before sorting its indices. The handler copies masked and object arrays and preserves record array access.
- `obs` and `var` have private DataFrames. With pandas 3, columns can share storage through copy-on-write.
  On pandas 2 the handler copies selected columns eagerly.
  Never write through `.array`, `.values` or a NumPy view of a borrowed column. Copy the column first.
  Metadata containers in `uns` are copied, but numeric arrays inside them can still share storage.
- Dask arrays share a graph. Copy a block inside a task before calling an in-place function on it.
  Other tasks can depend on the same block.
- Backed arrays can refer to the source store. Never write through them, even if the backend allows it.

### Why can a result include `.raw` when a step cannot read it?

A whole result preserves the caller’s `.raw`. A step receives only fields the handler can select, and
`.raw` is outside that set. Reading the whole AnnData, including loading a base with `fields=None`,
therefore fails if `.raw` is present. Select explicit fields or remove `.raw` from a private copy.

Planning catches this for existing files. For objects supplied by the caller or produced by earlier
steps, the handler checks when it builds the step’s selection.

## Bases and stores

A **store** is one written by `anndata:write`; any other AnnData file, zarr or `.h5ad`, is a **base**. A written store
holds the obs and var names, so it can also be read as a base.

- `anndata:load` reads a base and its stores, `[base, *stores]`, as one AnnData. The `AnnDataPaths` handler
  reads shapes and field encodings from metadata without loading axis names. Every store must match the
  base’s shape and each field may occur only once across all paths. The loader uses `read_anndata` from
  anndata-utils and takes observation and variable names from the base.

- Each field is read into memory, or `lazy` (a dask array), or `backed`
  (left on disk: a zarr array or a sparse dataset). `obs` and `var` columns are pandas Series.

- Only arrays in zarr files can be lazy or backed: not `obs`, `var` or `uns` fields, and nothing of an `.h5ad` file.
  A field in both `lazy` and `backed`, or in either but not in `fields`, is refused.

- `anndata:write` writes the fields it reads, with the obs and var names, to a new zarr store, as anndata writes it.
  For example, a later plan can load `[cells.zarr, pca.zarr]` to read the original X and a saved `[obsm, pca]` together.

- `anndata:select` and `anndata:sort` without a `target` make their output in memory.
  With a `target`, `anndata:sort` reorders Dask arrays lazily and computes them when writing the zarr
  store. The `budget` controls reads of backed arrays. Dask uses its own chunks. Fields encoded as
  `array`, `csr_matrix` or `csc_matrix` return backed. Fields encoded as `string-array` return in memory.

- Each step says whether it takes a field in memory, lazy or backed, and refuses the others before computing.
  For a step that takes a field only in memory, load that field without `lazy` or `backed`.
