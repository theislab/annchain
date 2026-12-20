# annchain

Steps on [AnnData](https://anndata.readthedocs.io) that declare the fields they read and write: load, select, sort,
normalize, find highly variable genes, PCA, spatial neighbours, write. Chained into a YAML plan, they are checked as a
whole, from the files’ metadata, before any data is read: a step that reads a field no input or earlier step provides
fails the check, not the run an hour in.

```bash
pip install "annchain[scanpy]"
```

```yaml
inputs: {cells: cells.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}}
  - {step: "scanpy:normalize_total", inputs: {adata: adata}, use: [layers, null], out: [layers, norm]}
  - {step: "scanpy:log1p", inputs: {adata: adata}, use: [layers, norm], out: [layers, lognorm]}
  - {step: "scanpy:highly_variable_genes", inputs: {adata: adata}, use: [layers, lognorm], n_top: 2000, out: [var, hvg]}
  - {step: "scanpy:pca", inputs: {adata: adata}, use: [layers, lognorm], mask_var: [var, hvg], out: [obsm, pca]}
  - {step: "anndata:write", inputs: {adata: adata}, target: pca.zarr, fields: [[obsm, pca], [varm, pca], [uns, pca]]}
```

Point it at a `counts` layer that `cells.zarr` does not have and drop the `highly_variable_genes` step, and the check reports both
problems at once:

```pycon
>>> annchain_core.Plan.load("plan.yaml").check()
PlanError: step 2 (scanpy:normalize_total): reads ['[layers, counts]'] of 'adata', which no input or earlier step provides
step 4 (scanpy:pca): reads ['[var, hvg]'] of 'adata', which no input or earlier step provides
```

Add `lazy: [[layers, null]]` to the load step to read X as a Dask array. Both `scanpy:normalize_total`
and `scanpy:log1p` keep their results lazy.

Run `annchain check plan.yaml` to check a file or `annchain chain -f plan.yaml` to run it. Both commands
catch known representation conflicts, such as loading X with `backed` before normalization. In Python, pass
`preflight=annchain.preflight` to `check` or `run` for the same checks.

`annchain list` shows the installed steps and `annchain bind STEP --set KEY=VALUE` shows what one reads and writes.

- [Documentation](https://annchain.readthedocs.io): every step, fields, bases and stores.
- [annchain-core](https://github.com/theislab/annchain-core): the engine, the plans and the checks.
- [Specification](https://github.com/theislab/annchain-core/blob/main/docs/spec.md): what annchain guarantees and what it requires of a step.
