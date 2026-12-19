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
  - {step: "scanpy:add_normalize_total", inputs: {adata: adata}, use: [layers, null], out: [layers, norm]}
  - {step: "scanpy:add_log1p", inputs: {adata: adata}, use: [layers, norm], out: [layers, lognorm]}
  - {step: "scanpy:add_highly_variable_genes", inputs: {adata: adata}, use: [layers, lognorm], n_top: 2000, out: [var, hvg]}
  - {step: "scanpy:add_pca", inputs: {adata: adata}, use: [layers, lognorm], mask_var: [var, hvg], out: [obsm, pca]}
  - {step: "anndata:write", inputs: {adata: adata}, target: pca.zarr, fields: [[obsm, pca], [varm, pca], [uns, pca]]}
```

Point it at a `counts` layer that `cells.zarr` does not have and drop the `add_highly_variable_genes` step, and the check reports both
problems at once:

```pycon
>>> annchain_core.Plan.load("plan.yaml").check()
PlanError: step 2 (scanpy:add_normalize_total): reads ['[layers, counts]'] of 'adata', which no input or earlier step provides
step 4 (scanpy:add_pca): reads ['[var, hvg]'] of 'adata', which no input or earlier step provides
```

From a shell or a workflow engine, the `annchain` command does the same: `annchain check plan.yaml`, then
`annchain chain -f plan.yaml`; `annchain list` shows the installed steps and `annchain bind STEP --set KEY=VALUE`
what one reads and writes. It uses only annchain-core’s public API.

- [Documentation](https://annchain.readthedocs.io): every step, fields, bases and stores.
- [annchain-core](https://github.com/theislab/annchain-core): the engine, the plans and the checks.
- [Specification](https://github.com/theislab/annchain-core/blob/main/docs/spec.md): what annchain guarantees and what it requires of a step.
