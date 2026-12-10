# Save and Load Fitted Results

bayesDREAM can save and reload the fitted results from each stage of the
workflow. These methods save fit outputs, not a complete Python model or its
input data. To load results in a new process, initialize the model again with
the corresponding data and add any modalities you want to load.

## Quick reference

| Fit | Save | Load | Results |
| --- | --- | --- | --- |
| Technical (`fit_ntc`) | `save_ntc_fit()` | `load_ntc_fit()` | Technical parameters and posterior samples, stored per modality |
| Cis (`fit_cis`) | `save_cis_fit()` | `load_cis_fit()` | Cis posterior samples and cell-level `x_true` |
| Trans (`fit_trans`) | `save_trans_fit()` | `load_trans_fit()` | Trans posterior samples, stored per modality |

By default, files go to `model.output_dir / model.label`. Pass `output_dir=` to
a save method or `input_dir=` to a load method to use a different directory;
that directory is used directly, without appending the model label.

## Save each fit

After initializing and fitting the model, save each stage before moving to the
next one:

```python
model.set_technical_groups(["cell_line"])
model.fit_ntc(sum_factor_col="sum_factor")
model.save_ntc_fit()

model.fit_cis(sum_factor_col="sum_factor")
model.save_cis_fit()

model.fit_trans(
    sum_factor_col="sum_factor",
    function_type="additive_hill",
)
model.save_trans_fit()
```

The save methods return a dictionary of the files they wrote. Reusing the
default directory lets each stage save its outputs alongside the others. Use
the sum-factor column configured for your analysis; if you use an adjusted
column, create it before fitting.

## Continue in a new process

Recreate the model with the same cell metadata, count data, cis feature, and
modality definitions. Add the modalities whose results you plan to load before
calling the load methods.

```python
from bayesDREAM import bayesDREAM

model = bayesDREAM(
    meta=meta,
    counts=counts,
    cis_gene="GFI1B",
    output_dir="./results",
    label="GFI1B_analysis",
)
# Re-add any secondary modalities from the original model before loading.
model.set_technical_groups(["cell_line"])

model.load_ntc_fit()
model.load_cis_fit()
model.load_trans_fit()
```

The usual order is technical, then cis, then trans. To continue fitting after
loading:

- Load the technical fit before `fit_cis()`.
- Load the technical and cis fits before `fit_trans()`.
- `fit_trans()` defaults to `x_uncertainty="sample"` and requires the full cis
  posterior samples. Load cis results with the default `lean=False` for this
  workflow.

If you use a custom directory, pass it to the matching load method:

```python
model.load_ntc_fit(input_dir="./results/technical")
model.load_cis_fit(input_dir="./results/cis")
```

## Saving or loading selected modalities

`save_ntc_fit()`, `load_ntc_fit()`, `save_trans_fit()`, and
`load_trans_fit()` accept a `modalities` list. By default, they include all
modalities present on the model.

```python
model.save_ntc_fit(modalities=["gene", "atac"])
model.save_trans_fit(modalities=["atac"])

# In a new model, add the same modalities before loading them.
model.load_ntc_fit(modalities=["gene", "atac"])
model.load_trans_fit(modalities=["atac"])
```

Model-level technical or trans results are included automatically when the
primary modality is selected. If you save only a secondary modality, those
model-level results are not included. `save_ntc_fit()` and `load_ntc_fit()`
also have `save_model_level=` and `load_model_level=` options when you need to
override this behavior.

Trans results are saved per modality. Technical and trans posterior files
include feature identifiers so the loaders can align results with the model's
features. The cis loader aligns cell-level results by cell name. Keep the data
and modality definitions consistent between fitting and loading. If current cells
or features differ, `load_cis_fit(subset_cells=True)` and
`load_trans_fit(subset_features=True)` can subset the model in place to the
fitted cells or features, respectively.

## Full posterior samples and lean loading

By default, load methods keep the full posterior draws. For technical and cis
fits, `lean=True` loads a smaller representation containing posterior medians
and 95% credible interval bounds instead of the original draws:

```python
model.load_ntc_fit(lean=True)
model.load_cis_fit(lean=True)
```

Lean loading is useful for NTC/cis summary export or workflows that only need
point estimates and intervals. It is not a replacement for full posterior samples:

- Most plots that use posterior draws need the default full load.
- The default `fit_trans(x_uncertainty="sample")` needs the full cis posterior.
- `load_trans_fit(lean=True)` is not implemented.
- A lean-loaded technical or cis fit cannot be re-saved as if it contained the
  original full posterior.

Use the default `lean=False` when you need full uncertainty propagation or
plan to continue with the standard trans-fitting workflow.

## Common issues

**Files are not found:** Check that the load directory matches the save
directory. The default includes both `model.output_dir` and `model.label`.

**A modality is missing:** Add that modality to the model before loading it,
and use the same modality name as when the fit was saved.

**Features or cells do not match:** Keep the input data and model configuration
consistent. For trans and cis loads, use the `subset_features` or
`subset_cells` options only when you intentionally want the model reduced to
the fitted feature or cell set.

For in-memory access to modality data and fit results, see
[Accessing Data and Results](./DATA_ACCESS.md). For CSV summaries intended for
downstream analysis, see the [Summary Export Guide](./SUMMARY_EXPORT_GUIDE.md).
