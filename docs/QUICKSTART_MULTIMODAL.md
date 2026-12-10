# Multi-modal quick start

This guide shows how to combine gene expression with other measurements in
bayesDREAM. You will create a model with a gene as the cis feature, add a
second modality, and fit trans effects separately for each modality.

For installation and a gene-only introduction, start with the
[README](../README.md) and [installation guide](../INSTALLATION.md).

## How the pieces fit together

A **modality** is a collection of measurements, its feature annotations, and
the distribution used to model them. For example, gene counts and continuous
splicing scores can be two modalities in the same model.

The primary modality defines the cis feature and must contain negative
binomial count data. When you select a cis gene, bayesDREAM extracts it into
a separate `cis` modality; the primary `gene` modality contains the remaining
features. Additional modalities do not automatically get a cis feature.

The usual fitting sequence is:

1. Define technical groups and run `fit_ntc()` for the primary modality.
2. Run `fit_ntc(modality_name=...)` for each additional modality you want to fit.
3. Run `fit_cis()` once for the cis feature.
4. Run `fit_trans()` separately for each modality of interest.

Adding a modality alone does **not** fit it. Each modality stores its own NTC
and trans results; the cis fit supplies the shared cis-expression input.
Fitting can take time and memory, so plan larger analyses with the
[memory guide](MEMORY_REQUIREMENTS.md).

## Example: gene counts and continuous scores

This example expects three CSV files:

| File | Contents |
|---|---|
| `cell_metadata.csv` | One row per cell, with `cell`, `guide`, `target`, `sum_factor`, and `cell_line` columns. Label non-targeting controls `ntc`. |
| `gene_counts.csv` | Raw gene counts, with genes in rows and cell IDs in columns. Include the cis gene `GFI1B`. |
| `scores.csv` | Continuous feature scores, with features in rows and cell IDs in columns. |

Use your own cis gene and technical grouping column in place of `GFI1B` and
`cell_line`. The CSV examples use the first column as the feature index.
Feature metadata is optional for the primary gene counts; provide it if you
need to map identifiers to gene names.

```python
import pandas as pd
from bayesDREAM import bayesDREAM

meta = pd.read_csv("cell_metadata.csv")
gene_counts = pd.read_csv("gene_counts.csv", index_col=0)
scores = pd.read_csv("scores.csv", index_col=0)

model = bayesDREAM(
    meta=meta,
    counts=gene_counts,
    cis_gene="GFI1B",
    output_dir="./results",
    label="genes_and_scores",
)

# Add the continuous measurements as a normal-distributed modality.
model.add_custom_modality(
    name="scores",
    counts=scores,
    feature_meta=pd.DataFrame({"feature": scores.index}),
    distribution="normal",
)

print(model.list_modalities())

# Fit technical variation separately for genes and scores.
model.set_technical_groups(["cell_line"])
model.fit_ntc(sum_factor_col="sum_factor")
model.fit_ntc(modality_name="scores", sum_factor_col=None)

# Adjust gene size factors and fit the shared cis expression.
model.adjust_ntc_sum_factor(covariates=["cell_line"])
model.fit_cis(sum_factor_col="sum_factor_adj")

# Fit gene and score responses separately.
model.fit_trans(
    sum_factor_col="sum_factor_adj",
    function_type="additive_hill",
)
model.fit_trans(
    modality_name="scores",
    sum_factor_col=None,
    function_type="single_hill",
)

model.save_ntc_fit()
model.save_cis_fit()
model.save_trans_fit()
```

`sum_factor_adj` is created by `adjust_ntc_sum_factor()` for the primary
count modality; it is not assumed to exist in the input CSV. Normal scores
do not use count size factors, so the example passes `sum_factor_col=None`.
The default trans fit samples from the cis posterior, so run `fit_cis()`
before fitting trans effects.

The input tables need not have identical cell order. For a custom DataFrame,
columns identify cells: cells outside the model are dropped, and model cells
absent from the DataFrame are excluded from that modality. Ensure the
remaining cells include suitable NTCs for the technical groups you fit.

**Check retained continuous features:** the current modality initialization
also filters normal and Student-t features whose sum across retained cells is
below 1, even if they vary. This can remove centered or negative-valued
scores. Inspect `model.get_modality("scores").feature_meta` before fitting;
NTC fitting can apply further filtering.

## Add other modalities

The following recipes assume you have already created `model` as above. Each
recipe requires its own prepared data. After adding a modality, fit its NTC
and trans models as described below.

### Transcripts

Transcript counts are a table of transcripts by cells. `transcript_meta`
must contain a `transcript_id` column matching the count-table row IDs and
one of `gene`, `gene_name`, or `gene_id`.

```python
tx_counts = pd.read_csv("transcript_counts.csv", index_col=0)
tx_meta = pd.read_csv("transcript_metadata.csv")

model.add_transcript_modality(
    transcript_counts=tx_counts,
    transcript_meta=tx_meta,
    modality_types=["counts", "usage"],
)
```

This adds `transcript_counts` (negative binomial, one feature per transcript)
and `transcript_usage` (multinomial isoform usage, grouped by gene). Choose
`modality_types="counts"` or `"usage"` if you only need one. The count
modality needs its own size factors before fitting; see
[size factors for additional count modalities](#size-factors-for-additional-count-modalities).

### ATAC-seq

ATAC input contains region counts by cell. `region_meta` must have
`region_id`, `region_type`, `chrom`, `start`, `end`, and `gene` columns;
`region_type` is `promoter`, `gene_body`, or `distal`. Promoter and gene-body
regions require an associated gene. Metadata rows must be in the same order
as the rows of the count table.

```python
atac_counts = pd.read_csv("atac_counts.csv", index_col=0)
region_meta = pd.read_csv("atac_metadata.csv")

model.add_atac_modality(
    atac_counts=atac_counts,
    region_meta=region_meta,
)
```

The default name is `atac`, and its counts use a negative binomial
distribution. With the gene-based model above, this adds ATAC as a trans
modality; it does not replace the existing cis gene. Supply ATAC-specific
size factors before fitting it.

### Prepared splicing data

Splicing quantities must be prepared outside bayesDREAM. Add them with
`add_custom_modality()`: binomial data need numerator and denominator counts;
multinomial data need a feature-by-cell-by-category count array.
`add_splicing_modality()` is no longer available.

For example, to add prepared exon inclusion and total counts:

```python
inclusion = pd.read_csv("exon_inclusion.csv", index_col=0)
total = pd.read_csv("exon_total.csv", index_col=0)
total = total.loc[inclusion.index, inclusion.columns]
exon_meta = pd.DataFrame({"feature": inclusion.index})

model.add_custom_modality(
    name="exon_skip",
    counts=inclusion,
    feature_meta=exon_meta,
    distribution="binomial",
    denominator=total,
)
```

The numerator and denominator must refer to the same features and cells in
the same order; the denominator must represent total counts, not a
precomputed proportion. See the [splicing loader guide](SPLICING_LOADER_GUIDE.md)
for prepared input layouts and examples for donor and acceptor usage.

### Size factors for additional count modalities

Secondary negative-binomial modalities, such as ATAC or transcript counts,
need their own cell-indexed `sum_factors` DataFrame **before** `fit_ntc()` or
`fit_trans()`. Calculate appropriate size factors for that modality upstream;
the gene size factors are not automatically copied to it.

For example, if `atac_size_factors.csv` contains `cell` and `sum_factor`:

```python
atac = model.get_modality("atac")
atac_sf = pd.read_csv("atac_size_factors.csv").set_index("cell")
atac.sum_factors = atac_sf.loc[atac.cell_names, ["sum_factor"]]
```

Use a unique index and finite, positive factors for every retained modality
cell. Replace `"atac"` with `"transcript_counts"` and use the corresponding
size factors for transcript counts.

## Fit an added modality

First call `set_technical_groups()` and fit the primary NTC and cis models,
as in the complete example. Then run one NTC fit and one trans fit for each
added modality. For example:

```python
# Negative binomial: requires the modality's own sum_factors.
model.fit_ntc(modality_name="atac", sum_factor_col="sum_factor")
model.fit_trans(
    modality_name="atac",
    sum_factor_col="sum_factor",
    function_type="single_hill",
)

# Binomial: uses the denominator stored when the modality was added.
model.fit_ntc(modality_name="exon_skip", sum_factor_col=None)
model.fit_trans(
    modality_name="exon_skip",
    sum_factor_col=None,
    function_type="single_hill",
    min_denominator=3,
)
```

These are separate examples: add and prepare `atac` or `exon_skip` before
running its calls. For multinomial modalities, use the same fitting pattern
as the binomial example, but set `modality_name` to your multinomial modality.
Both binomial and multinomial trans fits require `min_denominator`; choose a
coverage threshold appropriate to your data (`0` disables this filtering).
The modality's distribution and binomial denominator are detected
automatically.

## Inspect and save results

```python
print(model.list_modalities())

scores_mod = model.get_modality("scores")
print(scores_mod.dims)
print(scores_mod.feature_meta.head())
print(scores_mod.posterior_samples_ntc.keys())
print(scores_mod.posterior_samples_trans.keys())

# Optional: export a feature-level trans summary for this modality.
model.save_trans_summary(modality_name="scores")
```

`list_modalities()` returns a table of modalities, dimensions, and fit status.
The posterior dictionaries are available after the corresponding fits;
`model.posterior_samples_trans` refers to the primary modality, not every
modality. `save_ntc_fit()` and `save_trans_fit()` save available modality
results; pass `modalities=[...]` to select specific ones. See the
[data access guide](DATA_ACCESS.md), [save/load guide](SAVE_LOAD_GUIDE.md),
and [summary export guide](SUMMARY_EXPORT_GUIDE.md) for details.

## Data formats and common problems

| Distribution | Input | Example |
|---|---|---|
| `negbinom` | 2D features × cells, with size factors | Gene, transcript, or ATAC counts |
| `normal` / `studentt` | 2D features × cells | Continuous scores |
| `binomial` | 2D numerator and matching denominator counts | Exon inclusion / total reads |
| `multinomial` | 3D features × cells × categories | Isoform or splice-site usage |

- **Missing modality or features:** check `model.list_modalities()` and the
  modality's `feature_meta`. Loading can filter features for low totals or
  zero variation, including continuous scores as noted above.
- **Missing technical fit:** run `fit_ntc(modality_name=...)` for the
  modality before `fit_trans()`.
- **Missing size factors:** assign a cell-indexed `sum_factors` table to each
  additional negative-binomial modality, and use the correct column name.
- **Cell or feature mismatch:** check that cell IDs match, feature metadata
  rows correspond to count rows, and binomial numerator and denominator have
  matching shapes and ordering. For NumPy arrays, pass `cell_names` explicitly
  rather than relying on an assumed order.
- **Binomial or multinomial trans fit asks for `min_denominator`:** provide a
  threshold appropriate to the data, including `0` for no coverage filtering.

For further fitting choices and interpretation, see the
[trans fitting guide](FIT_TRANS_GUIDE.md) and [API reference](API_REFERENCE.md).
For multiple guides per cell, see the [high-MOI guide](HIGH_MOI_GUIDE.md).
