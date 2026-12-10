# Accessing Data and Results

This guide shows where bayesDREAM keeps input data and fitted results, and how
to keep feature and cell labels aligned when working with them in Python.

## Start with a modality

Each modality owns its counts, feature metadata, cell names, and modality-level
fit results. Use `get_modality()` to access them:

```python
model.list_modalities()  # Names, distributions, sizes, and fit status

primary = model.get_modality(model.primary_modality)
print(primary.feature_ids[:5])
print(primary.cell_names[:5])
print(primary.counts.shape)
```

`model.primary_modality` is usually `"gene"`, but can have another name. If a
cis feature has been selected, its data is stored separately:

```python
if "cis" in model.modalities:
    cis = model.get_modality("cis")
```

The primary modality then contains the remaining features. If you deferred
choosing a cis gene, the primary modality initially contains the full panel;
`add_cis_gene()` extracts the selected feature later.

**Do not use `model.counts` to retrieve the input matrix.** The model releases
that temporary attribute after initialization to save memory. Access counts
through the relevant modality instead. If you need an untouched copy of the
input, keep it before creating the model: modalities may filter features that
are constant or have too few observations.

## Counts and their shapes

`modality.counts` is usually a NumPy array; sparse inputs remain sparse.
Two-dimensional modalities use `modality.cells_axis` to identify the cell
dimension. Multinomial data has three dimensions:

| Distribution | Data layout | Additional data |
| --- | --- | --- |
| `negbinom`, `normal`, `studentt` | 2D: features and cells | — |
| `binomial` | 2D: features and cells | `modality.denominator` holds trial counts |
| `multinomial` | 3D: features, cells, categories | Category labels and padding are modality-specific |

For example, the primary gene modality is ordinarily features × cells:

```python
gene = model.get_modality(model.primary_modality)
gene_counts = gene.counts
```

Convert a sparse 2D matrix to dense only when it fits in memory:

```python
import numpy as np
import pandas as pd
from scipy import sparse

values = (
    gene.counts.toarray()
    if sparse.issparse(gene.counts)
    else np.asarray(gene.counts)
)

if gene.cells_axis == 1:
    gene_counts_df = pd.DataFrame(
        values, index=gene.feature_ids, columns=gene.cell_names
    )
else:
    gene_counts_df = pd.DataFrame(
        values, index=gene.cell_names, columns=gene.feature_ids
    )
```

This conversion is for two-dimensional data. Keep multinomial arrays in their
three-dimensional form rather than flattening the category axis.

## Use count data with Scanpy

For a 2D count modality, AnnData expects cells × features. Transposing the
modality counts keeps sparse matrices sparse, while the explicit lookup keeps
cell metadata in the same order as the counts. This example requires
`anndata` (usually installed with Scanpy):

```python
import anndata as ad

gene = model.get_modality(model.primary_modality)
if gene.cell_names is None:
    raise ValueError("AnnData conversion requires named cells.")

obs = model.meta.set_index("cell").loc[gene.cell_names].copy()
adata = ad.AnnData(
    X=gene.counts.T,
    obs=obs,
    var=gene.feature_meta.copy(),
)
```

## Feature identifiers and annotations

Use `feature_ids` as the ordered list of identifiers for a modality. The rows
of `feature_meta` correspond to those identifiers, and the metadata index is
the feature ID:

```python
feature_id = gene.feature_ids[0]
feature_info = gene.feature_meta.loc[feature_id]
one_feature = gene.get_feature_subset([feature_id])
```

Feature names are not guaranteed to be gene symbols: they may be stable IDs,
peak names, transcript IDs, or another identifier chosen when the modality was
created. Use `feature_meta` to retrieve annotations such as gene names or
coordinates.

## Cell metadata and alignment

`model.meta` contains cell-level metadata, including the `"cell"` column.
Metadata fields depend on how the model was initialized. In single-guide mode,
the table commonly includes `"guide"` and `"target"`; in high-MOI mode, guide
assignments are represented separately and a per-cell `"guide"` column should
not be assumed.

A modality's `cell_names` gives the order of its cell dimension. Do not assume
that it has the same cell order as `model.meta` or another modality. During
initialization, modalities with cell names are filtered to retained model
cells, but they keep their own order; a modality without cell names cannot be
aligned automatically.

To select cells by metadata, match the names against the modality you are
using:

```python
cells_of_interest = model.meta.loc[
    model.meta["cell_line"].eq("K562"), "cell"
].tolist()
if gene.cell_names is None:
    raise ValueError("This modality has no cell names for label-based alignment.")
available_cells = set(gene.cell_names)
cells_of_interest = [cell for cell in cells_of_interest if cell in available_cells]

gene_subset = gene.get_cell_subset(cells_of_interest)
```

`get_cell_subset()` and `get_feature_subset()` accept names when the modality
has the corresponding identifiers, or positional indices otherwise. If using
indices, calculate them in that modality's own order.

## Size factors and other metadata

Cell annotations live in `model.meta`; feature annotations live in each
modality's `feature_meta`. For negative-binomial modalities, size-factor
columns are stored in that modality's `sum_factors` table, indexed by cell
name. Adjusted or refitted size factors are not necessarily columns in
`model.meta`.

```python
gene = model.get_modality(model.primary_modality)
if gene.sum_factors is not None:
    print(gene.sum_factors.head())
```

For transcript, splicing, ATAC, and custom-modality input conventions, see
[the multimodal quickstart](./QUICKSTART_MULTIMODAL.md) and
[the splicing loader guide](./SPLICING_LOADER_GUIDE.md).

## Fitted results

Technical and trans results are stored on the modality they belong to. Cis
results are stored on the model:

```python
gene = model.get_modality(model.primary_modality)

ntc_samples = gene.posterior_samples_ntc
trans_samples = gene.posterior_samples_trans
cis_samples = model.posterior_samples_cis
```

These values are `None` until the corresponding fit has run. A modality's
posterior dictionaries contain PyTorch tensors; inspect their keys and shapes
before indexing, since parameter shapes depend on the fit and distribution.
The model-level `model.posterior_samples_trans` is a convenience alias for the
primary modality only; prefer accessing the results on the modality.

After `fit_cis()`, `model.x_true` is the posterior median cis expression for
each cell, not one value per guide. It follows the cell order in `model.meta`.
For per-cell uncertainty, use the posterior samples:

```python
import pandas as pd
import torch

x_samples = model.posterior_samples_cis["x_true"]  # samples × cells

cis_by_cell = pd.DataFrame({
    "cell": model.meta["cell"].to_numpy(),
    "x_true_median": x_samples.median(dim=0).values.cpu().numpy(),
    "x_true_lower": torch.quantile(x_samples, 0.025, dim=0).cpu().numpy(),
    "x_true_upper": torch.quantile(x_samples, 0.975, dim=0).cpu().numpy(),
})
```

To summarize trans posterior tensors by feature, use the shared helper rather
than assuming the feature axis is always the last dimension. Multinomial
results also have a category axis:

```python
from bayesDREAM.utils import feature_axis, modality_feature_axis_kwargs

gene = model.get_modality(model.primary_modality)
samples = gene.posterior_samples_trans["A"]
axis = feature_axis(
    samples,
    len(gene.feature_ids),
    **modality_feature_axis_kwargs(gene),
)
```

An axis of `None` means that tensor does not have an identifiable feature
dimension. For parameter interpretation and dose-response calculations, see
[the trans-fitting guide](./FIT_TRANS_GUIDE.md) rather than reconstructing
predictions from averaged parameters.

## Exporting results

Use bayesDREAM's save/load methods for fitted parameters and its summary
methods for analysis-ready tables. These preserve modality-specific results
and avoid relying on internal object serialization:

```python
model.save_ntc_fit()
model.save_cis_fit()
model.save_trans_fit()

model.save_cis_summary()
model.save_trans_summary()
```

See the [save/load guide](./SAVE_LOAD_GUIDE.md) and
[summary export guide](./SUMMARY_EXPORT_GUIDE.md) for options and output
formats.
