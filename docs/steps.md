# Steps

In a Python plan, `annchain.add_pca` and `"scanpy:add_pca"` name the same registered step.
Use `inputs` to bind data and supply parameters by name. Run the plan even for one step.
A parameter without a default is required.
`annchain bind STEP --set KEY=VALUE ...` shows what a step reads and writes with given parameters.

```{toctree}
:maxdepth: 1

steps/anndata
steps/scanpy
steps/squidpy
```

## A longer plan

A perturbation screen prepared for sckitflow: drugs held out whole with the controls in every split, normalized, and
highly variable genes and a PCA fitted on the training cells. annchain has no step that makes a mask: the screen
holds `is_control`, and the project’s own step writes `fit`, the cells labelled `train` or `all`.

```yaml
inputs: {cells: screen.zarr}
steps:
  - {step: "anndata:load", inputs: {source: cells}, fields: [[layers, counts], [obs]]}
  - step: "anndata:add_split_labels"
    inputs: {adata: adata}
    out: [obs, split]
    group_by: [[obs, drug]]
    shared: [obs, is_control]
  - {step: "screen:add_fit_mask", inputs: {adata: adata}, use: [obs, split], out: [obs, fit]}
  - {step: "scanpy:add_normalize_total", inputs: {adata: adata}, use: [layers, counts], out: [layers, norm]}
  - {step: "scanpy:add_log1p", inputs: {adata: adata}, use: [layers, norm], out: [layers, lognorm]}
  - step: "scanpy:add_highly_variable_genes"
    inputs: {adata: adata}
    use: [layers, lognorm]
    out: [var, hvg]
    n_top: 2000
    mask_obs: [obs, fit]
  - step: "scanpy:add_pca"
    inputs: {adata: adata}
    use: [layers, lognorm]
    out: [obsm, pca]
    mask_var: [var, hvg]
    mask_obs: [obs, fit]
  - {step: "anndata:write", inputs: {adata: adata}, target: prepared.zarr}
```
