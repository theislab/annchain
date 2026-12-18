# Steps

In Python each step is a function of `annchain` with the same name: `annchain.add_pca` is `anndata:add_pca`. Its data
inputs come first; its parameters are keyword arguments. A parameter without a default is required.
`annchain bind STEP --set KEY=VALUE ...` shows what a step reads and writes with given parameters.

```{toctree}
:maxdepth: 1

steps/anndata
steps/squidpy
```

## A longer plan

A perturbation screen prepared for sckitflow: drugs held out whole with the controls in every split, normalized, and
highly variable genes and a PCA fitted on the training cells.

```yaml
inputs: {cells: screen.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, counts], [obs]]}
  - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, drug], values: [DMSO], out: [obs, is_control]}
  - step: "anndata:add_split_labels"
    inputs: {adata: adata}
    out: [obs, split]
    group_by: [[obs, drug]]
    shared: [obs, is_control]
  - {step: "anndata:add_mask", inputs: {adata: adata}, use: [obs, split], values: [train, all], out: [obs, fit]}
  - {step: "anndata:add_normalized", inputs: {adata: adata}, use: [layers, counts], out: [layers, lognorm]}
  - step: "anndata:add_hvg"
    inputs: {adata: adata}
    use: [layers, lognorm]
    out: [var, hvg]
    n_top: 2000
    mask_obs: [obs, fit]
  - step: "anndata:add_pca"
    inputs: {adata: adata}
    use: [layers, lognorm]
    out: [obsm, pca]
    mask_var: [var, hvg]
    mask_obs: [obs, fit]
  - {step: "anndata:write", inputs: {adata: adata}, target: prepared.zarr}
```

