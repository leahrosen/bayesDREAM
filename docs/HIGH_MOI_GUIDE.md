# High-MOI guide

In a high-multiplicity-of-infection (high-MOI) experiment, a cell can carry
several perturbation guides. bayesDREAM represents this with a cell-by-guide
assignment matrix and a separate table describing each guide. This guide
covers preparing those inputs, fitting the model, and interpreting combined
guide effects.

## When to use high-MOI mode

Use high-MOI mode when the guide identities for each cell are known and a cell
may carry more than one guide. If each cell has exactly one assigned guide,
the standard `meta['guide']` workflow is simpler.

High-MOI fitting models the combined effect of all retained guides in a cell.
It does not estimate an independent effect for every possible guide
combination.

## Prepare the inputs

High-MOI mode uses:

1. `meta`: one row per cell, including `cell`, `sum_factor`, and any technical
   covariates. A per-cell `guide` or `target` column is not required.
2. `guide_assignment`: a **dense, binary** NumPy-compatible matrix with shape
   `(n_cells, n_guides)`. Rows must be in the same order as `meta`; columns
   must be in the same order as the rows of `guide_meta`.
3. `guide_meta`: one row per guide, with a `guide` column and normally a
   `target` column.

The model can auto-transpose an unambiguous matrix supplied as
`(n_guides, n_cells)`, but prepare it in the documented cell-by-guide
orientation rather than relying on that fallback. Sparse matrices are not
supported for `guide_assignment`; converting a large sparse matrix to dense
can require substantial memory.

```python
import numpy as np
import pandas as pd

meta = pd.read_csv("cell_meta.csv")
guide_assignment = np.load("guide_assignment.npy")
guide_meta = pd.read_csv("guide_meta.csv")

assert guide_assignment.ndim == 2
assert guide_assignment.shape[0] == len(meta)
assert guide_assignment.shape[1] == len(guide_meta)
assert set(np.unique(guide_assignment)).issubset({0, 1})
assert guide_meta["guide"].is_unique
```

`guide_meta['target']` should identify the gene targeted by each guide. Use
the canonical lowercase target name `'ntc'` for non-targeting controls.
Recognized NTC label variants are handled by parts of the code, but using one
consistent label avoids ambiguity.

### Ambiguous guide targets

If a guide can target more than one gene, pass a `guide_target` table with
`guide` and `target` columns. It may contain multiple rows per guide. This
mapping is used instead of `guide_meta['target']`, so the latter is optional
when `guide_target` is supplied.

```python
guide_target = pd.DataFrame({
    "guide": ["guide_A", "guide_B", "guide_B", "ntc_1"],
    "target": ["GFI1B", "GFI1B", "MYB", "ntc"],
})
```

The `guide` values in `guide_meta` and `guide_target` must match the guide
names associated with the assignment-matrix columns.

### Check the assignment threshold

When deriving assignments from guide-barcode counts, choose and inspect the
threshold using the experiment's own count distribution. There is no universal
threshold: an overly permissive threshold creates false assignments, while
an overly strict one can leave cells unassigned.

```python
# barcode_counts: cells × guides
threshold = 2  # Example only; choose based on your data.
guide_assignment = (barcode_counts.to_numpy() >= threshold).astype(np.uint8)

guides_per_cell = guide_assignment.sum(axis=1)
print("Cells with no assigned guides:", int((guides_per_cell == 0).sum()))
print("Cells with multiple assigned guides:", int((guides_per_cell > 1).sum()))
```

Before constructing the model, confirm that rows in `barcode_counts` are
ordered exactly like `meta['cell']`, and columns are ordered exactly like
`guide_meta['guide']`.

## How cells and guides are selected

For a selected cis gene, cells are classified using the targets of their
assigned guides. The precedence is:

1. **Excluded**: a cell carries a guide matching `exclude_guides`, or a guide
   targeting any gene in `exclude_targets`.
2. **Cis**: at least one assigned guide targets the selected cis gene.
3. **NTC**: at least one assigned guide is an NTC and no guide targets the cis
   gene.
4. **Other**: none of the above.

Excluded cells are removed. In the regular workflow, only NTC and cis cells
are kept. A cell with both a cis-targeting guide and an NTC guide is classified
as cis. Among the guides retained for fitting are NTC guides and guides
targeting the selected cis gene; other guide columns are pruned. These rules
also apply when guides have multiple possible targets.

For a cell with no assigned guides, the classification is `other`; it is not
included in the regular NTC-plus-cis fit.

## Fit one cis gene

Pass both high-MOI inputs to `bayesDREAM`. The following shows the standard
eager workflow, where the cis gene is selected at initialization:

```python
from bayesDREAM import bayesDREAM

model = bayesDREAM(
    meta=meta,
    counts=gene_counts,
    cis_gene="GFI1B",
    guide_assignment=guide_assignment,
    guide_meta=guide_meta,
    exclude_targets=["GENE_TO_EXCLUDE"],  # Optional.
    exclude_guides=["guide_to_exclude"],  # Optional.
    output_dir="./output",
    label="gfi1b_high_moi",
    device="cpu",  # Use "cuda" if an available GPU is configured.
)

model.set_technical_groups(["cell_line"])
model.fit_ntc(sum_factor_col="sum_factor")
model.adjust_ntc_sum_factor(
    covariates=["cell_line"],
    sum_factor_col_old="sum_factor",
    sum_factor_col_adj="sum_factor_adj",
)
model.fit_cis(sum_factor_col="sum_factor_adj")
model.refit_sumfactor(
    covariates=["cell_line"],
    sum_factor_col_old="sum_factor_adj",
    sum_factor_col_refit="sum_factor_refit",
)
model.fit_trans(
    sum_factor_col="sum_factor_refit",
    function_type="additive_hill",
)
```

If you prepared a many-to-many mapping for ambiguous guides, also pass
`guide_target=guide_target` to the constructor.

`fit_cis()` requires at least three guide columns with at least five cells
assigned to each after the model's cell filtering and guide expansion. This is
a minimum data check, not a guarantee of adequate statistical power; plan
replication and guide coverage for the experiment.

## Fit technical variation once, then choose cis genes

For a panel with many possible cis genes, leave `cis_gene` unset, fit
technical variation once, then copy the model and select a gene in each copy.
An explicit `label` is required when `cis_gene` is omitted.

```python
import copy
from bayesDREAM import bayesDREAM

ntc_model = bayesDREAM(
    meta=meta,
    counts=gene_counts,
    guide_assignment=guide_assignment,
    guide_meta=guide_meta,
    label="shared_ntc_fit",
    device="cpu",
)
ntc_model.set_technical_groups(["cell_line"])

# With cis_gene unset in high-MOI mode, fit_ntc defaults to use_all_cells=True.
ntc_model.fit_ntc(sum_factor_col="sum_factor")

for gene in ["GFI1B", "MYB"]:
    model = copy.deepcopy(ntc_model)
    model.add_cis_gene(gene)
    model.adjust_ntc_sum_factor(
        covariates=["cell_line"],
        sum_factor_col_old="sum_factor",
        sum_factor_col_adj="sum_factor_adj",
    )
    model.fit_cis(sum_factor_col="sum_factor_adj")
    model.refit_sumfactor(
        covariates=["cell_line"],
        sum_factor_col_old="sum_factor_adj",
        sum_factor_col_refit="sum_factor_refit",
    )
    model.fit_trans(
        sum_factor_col="sum_factor_refit",
        function_type="additive_hill",
    )
```

Because the cis gene is not yet known when `fit_ntc()` runs, its default
`use_all_cells=True` includes cells from all target groups in the technical
fit. This is useful when technical variation is shared across the panel, but
consider whether that assumption suits the experiment. After `add_cis_gene()`,
cells and guide columns are restricted to NTC plus the selected cis gene.

`add_cis_gene()` also works after `fit_ntc()` without re-fitting the technical
model: it transfers the cis feature's fitted technical parameters and trims
the saved results to the retained features. Run `adjust_ntc_sum_factor()`
after `add_cis_gene()` so the adjustment is created for the selected model's
final cell set.

## Guide covariates

By default, each guide has one guide-effect column. To allow guide effects to
vary across a covariate, pass `guide_covariates` at initialization. The model
splits each guide into one effect column per observed covariate combination
among cells carrying that guide. NTC guides can use a separate split via
`guide_covariates_ntc`.

```python
model = bayesDREAM(
    meta=meta,
    counts=gene_counts,
    cis_gene="GFI1B",
    guide_assignment=guide_assignment,
    guide_meta=guide_meta,
    guide_covariates=["cell_line"],
    guide_covariates_ntc=["cell_line"],
    label="gfi1b_by_cell_line",
)
```

Each covariate must exist in `meta`. Splitting increases the number of guide
effects and can make a design with sparse guide coverage harder to fit.
`guide_meta` and `guide_assignment` on the initialized model reflect the
retained and expanded guides; use those model attributes when matching fitted
guide effects back to guide metadata.

## How combined guide effects work

The cis model represents each guide's effect as an expression level
`x_eff_g` on the **linear** scale. It computes a weighted NTC reference
`weighted_mean_NTC` from NTC guide expression levels. For NTC guide \(g\), the
weight is \(w_g = \mathrm{cells\_per\_guide}_g / \sigma_{\mathrm{eff},g}\).
The reference is the weighted arithmetic mean of those linear-scale
expression levels:

\[
\mathrm{weighted\_mean}_{\mathrm{NTC}}
= \frac{\sum_{g \in \mathrm{NTC}} w_g x_{\mathrm{eff},g}}
        {\sum_{g \in \mathrm{NTC}} w_g}.
\]

For a cell carrying \(k\) retained guides, the model's log2-scale mean is

\[
\log_2(x_{\mathrm{mean}})
= \sum_{g \in \mathrm{cell}}\log_2(x_{\mathrm{eff},g})
- (k-1)\log_2(\mathrm{weighted\_mean}_{\mathrm{NTC}}).
\]

Equivalently, the mean log2 fold-change versus the weighted NTC reference is
the sum of the individual guide log2 fold-changes:

\[
\log_2(x_{\mathrm{mean}}/\mathrm{weighted\_mean}_{\mathrm{NTC}})
= \sum_{g \in \mathrm{cell}}
  \log_2(x_{\mathrm{eff},g}/\mathrm{weighted\_mean}_{\mathrm{NTC}}).
\]

Thus, effects are additive on the **log2 fold-change** scale, not by
subtracting the NTC reference from linear-scale expression values. The
cell-level `x_true` also includes modeled cell-level variation, so a sampled
`x_true` need not equal the deterministic mean above. The NTC reference is a
weighted average, not a guarantee that every NTC guide or NTC-guide
combination has exactly zero effect.

## Inspect assignments and fitted effects

Check the post-initialization guide panel and the number of assigned guides
per retained cell:

```python
print(model.guide_meta.head())
print("Assignment matrix:", model.guide_assignment.shape)
print("Cells with multiple retained guides:",
      int((model.guide_assignment.sum(axis=1) > 1).sum()))
```

After fitting, `model.guide_meta` describes the guide columns used by the
model, and `model.posterior_samples_cis` contains cis posterior samples. Use
positional indexing (`.iloc`) when matching matrix columns to guide metadata:

```python
for guide_idx, guide_row in model.guide_meta.reset_index(drop=True).iterrows():
    print(guide_row["guide"], guide_row.get("target"))
```

The model filters cells and guides during initialization, so the original
input arrays may no longer align with fitted posterior guide dimensions.

## Memory considerations

The assignment matrix is dense. Check its size before creating or converting
it:

```python
print(f"Assignment matrix: {guide_assignment.nbytes / 1024**3:.2f} GiB")
```

The model also creates a float32 tensor and may allocate temporary arrays
during filtering and guide expansion. Actual memory use is therefore higher
than the NumPy matrix alone. If the assignment matrix is too large, filter
irrelevant cells or guides before initialization where scientifically
appropriate; do not assume a sparse matrix can be passed directly.

## Troubleshooting

### Assignment matrix and metadata dimensions do not match

The expected shape is `(len(meta), len(guide_meta))`. Check that your rows and
columns are in the documented order:

```python
print("meta rows:", len(meta))
print("guide metadata rows:", len(guide_meta))
print("assignment shape:", guide_assignment.shape)
```

### Required high-MOI inputs are missing

Provide `guide_assignment` and `guide_meta` together. The `guide` column is
required in `guide_meta`; its `target` column is required unless you provide
`guide_target`.

### No cells are retained for the selected cis gene

Check that guide names match between the assignment matrix and metadata, and
that target names match `cis_gene`. With ambiguous guide targets, confirm the
`guide_target` table contains the expected mapping. Also check that
`exclude_targets` or `exclude_guides` is not removing those cells.

### Too few cells or guides for `fit_cis()`

After filtering and any covariate-based guide expansion, `fit_cis()` requires
at least three guides with five or more cells assigned to each. Review the
assignment threshold, guide coverage, and covariate splits.

### CUDA out-of-memory

The dense assignment matrix and its tensor copy contribute to memory use.
Reduce the input size where appropriate or use `device="cpu"` if a GPU is not
required. See [INSTALLATION.md](../INSTALLATION.md) for checking and setting up
CUDA.

For examples of fitting multiple modalities, see the
[Quickstart Multimodal guide](QUICKSTART_MULTIMODAL.md).
