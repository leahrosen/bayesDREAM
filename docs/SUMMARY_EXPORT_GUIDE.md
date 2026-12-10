# Summary Export Guide

bayesDREAM can write fitted results as CSV files and return them as pandas
DataFrames for further analysis. These are analysis summaries, not full fit
archives; use the [save/load guide](./SAVE_LOAD_GUIDE.md) to preserve fitted
posteriors for later pipeline stages.

## Export the three fit summaries

After fitting the model, call the summary method for each stage:

```python
ntc_df = model.save_ntc_summary()
cis_guide_df, cis_cell_df = model.save_cis_summary()
trans_df = model.save_trans_summary()
```

By default, files are written to `model.output_dir / model.label`. Each
method returns the DataFrame it writes. Summary files are:

| Method | File |
| --- | --- |
| `save_ntc_summary()` | `ntc_feature_summary_{modality}.csv` |
| `save_cis_summary()` | `cis_guide_summary.csv` and, by default, `cis_cell_summary.csv` |
| `save_trans_summary()` | `trans_feature_summary_{modality}.csv` |

Pass `output_dir=` to write directly to another directory. If you fit and
export different trans models for the same modality, use separate output
directories to avoid overwriting the same summary filename.

## Technical (NTC) summary

`save_ntc_summary()` exports one row per feature for one modality. It defaults
to the primary modality; choose another fitted modality with `modality_name`:

```python
ntc_df = model.save_ntc_summary(modality_name=model.primary_modality)
print(ntc_df.columns.tolist())
```

The table includes feature identity, modality and distribution, and
group-specific `alpha_y` columns such as
`group_0_alpha_y_median`, `group_0_alpha_y_lower`, and
`group_0_alpha_y_upper`. Depending on the fit, it may also include `mu_ntc`
and `o_y`. Multinomial summaries have additional category-specific alpha
columns.

**Important:** `alpha_y` is exported as a point estimate. Its `_lower` and
`_upper` columns currently repeat the point estimate; they are not credible
intervals. Do not interpret them as posterior uncertainty.

When a cis feature was selected and its technical fit is available, the
primary-modality table also includes a row for it.

## Cis summary

`save_cis_summary()` writes a guide-level table and, by default, a cell-level
table:

```python
guide_df, cell_df = model.save_cis_summary()
```

The guide-level output includes expression estimates and 95% intervals, cell
counts, and raw-count summaries. In single-guide mode, `x_true_median` is the
posterior median of each guide group's cell-level medians. In high-MOI mode,
the guide-level estimate is `x_eff_g_median` instead. Columns depend on the
guide mode:

- In single-guide mode, rows are keyed by `guide_used` when guide covariates
  split guides; the same guide can therefore appear in more than one row.
- In high-MOI mode, rows summarize guides and their target sets.

The cell-level output contains one row per cell, including cell identity,
target, cell-level `x_true` median and interval, and raw counts. It includes
guide columns only in single-guide mode.

To omit the cell-level file, the method returns only the guide-level
DataFrame:

```python
guide_df = model.save_cis_summary(include_cell_level=False)
```

The optional `x_ntc` argument can provide the fit_ntc baseline explicitly.
Otherwise, the summary uses available technical-fit results. The `x_ntc`
column is a reference value, not the denominator for the exported cis log2FC
columns: those use scale-matched NTC references (`x_true_ntc_matched` or
`x_eff_g_ntc_matched` for guide-level rows, and `x_ntc_matched` for cell-level
rows).

## Trans summary

`save_trans_summary()` exports results for the primary modality by default.
Use `modality_name` for a modality that has its own trans fit:

```python
trans_df = model.save_trans_summary(modality_name=model.primary_modality)
print(trans_df.columns.tolist())
```

The output includes feature identifiers and metadata, the fitted function
type, and fit-dependent parameter summaries. Hill parameter columns use the
current names, such as `A_median`, `Vmax_a_median`, `K_a_median`,
`EC50_a_median`, and `n_a_median`; additive fits also include component B
parameters. The exact columns vary with the function, distribution, and
enabled calculations, so inspect `trans_df.columns` before selecting fields.

When available, derived columns include:

- `observed_log2fc` (or `observed_delta_p` for binomial data): fitted effect
  over the observed cis-expression range.
- `full_log2fc_median` and interval bounds: fitted dynamic range over the
  theoretical range of cis expression.
- `fdr_alpha`, `fdr_beta`, `is_dependent`, `fit_type`, and `which_active`:
  Bayesian FDR and component-activity summaries when regularization is enabled.

`save_trans_summary()` can also export trans fits for `single_hill` and
`additive_hill`. Although `fit_trans()` supports `nested_hill`, the current
summary implementation does not produce the same full parameter summary for
that function type.

### Options for larger or specialized exports

The main options are:

- `compute_inflection` and `compute_derivative_roots`: include Hill
  inflection points and derivative-root summaries.
- `compute_log2fc_params`: include parameters and effects relative to NTC.
  This requires NTC posterior results, unless you provide `x_ntc` and `y_ntc`.
- `compute_lfc_ci`: compute effect-size intervals over posterior draws. This
  can be slow for large feature sets; setting it to `False` uses a faster
  approximation for those intervals.
- `max_features`: limit the export to the first N features, useful for
  checking an export before processing a large modality.
- `fdr_threshold`: set the cutoff used for the `is_dependent` summary
  (default `0.05`).

For example, skip the NTC-relative quantities when you do not need them:

```python
trans_df = model.save_trans_summary(compute_log2fc_params=False)
```

### Add the fitted effect at selected cis-expression changes

After exporting a trans summary, `add_y_at_x_log2fc()` adds the fitted curve's
y change at one or more x log2FC values, relative to the curve's own value at
the NTC x reference. For example, `-1` evaluates the curve after halving cis
expression; `+1` doubles it:

```python
model.save_trans_summary()
model.add_y_at_x_log2fc([-1, 1, float("-inf"), float("inf")])
```

By default, the method updates the saved CSV and returns the updated
DataFrame. It computes intervals over trans posterior draws. When dependency
gating is available, not-dependent features are set to zero without evaluating
the curve; fits without gating evaluate every feature. The output is
distribution-specific (`y_log2fc_at_*`, `y_diff_at_*`, or `delta_p_at_*`);
multinomial modalities are not supported by this method.

## Working with the exported tables

The returned DataFrames are convenient for filtering and plotting in Python.
The CSV files can also be loaded into R or other analysis tools:

```python
dependent = trans_df.loc[trans_df["is_dependent"].eq(True)]
```

For R, read the matching CSV with `readr::read_csv()` and inspect its column
names before plotting; output columns vary by fit and modality.

## Common issues

**Summary method reports that a fit is missing:** Run the corresponding fit
first. `save_ntc_summary()` requires an NTC fit for that modality;
`save_cis_summary()` requires `fit_cis()`; and `save_trans_summary()` requires
a trans fit for the selected modality.

**NTC-relative trans columns are missing or cannot be computed:** Run
`fit_ntc()` for the cis and trans modalities, or provide the `x_ntc` and
`y_ntc` values to `save_trans_summary()`. You can also set
`compute_log2fc_params=False` to skip those columns.

**A summary file was replaced:** Summary filenames are fixed for each
modality. Use a different `output_dir` when exporting alternate fits.

For in-memory model data, see [Accessing Data and Results](./DATA_ACCESS.md).
For parameter persistence and pipeline continuation, see the
[save/load guide](./SAVE_LOAD_GUIDE.md). For interpreting trans fits, see the
[trans-fitting guide](./FIT_TRANS_GUIDE.md).

## Column reference

The tables below describe columns produced by the current summary exporters.
Optional columns depend on the fit, modality, and export options. The
`_median`, `_lower`, and `_upper` suffixes usually indicate the posterior
median and 2.5%/97.5% quantiles. Exceptions and approximations are called out
below. Modality feature metadata may add further columns to the trans summary.

### NTC summary

| Column | When present | Meaning |
| --- | --- | --- |
| `feature` | Always | Resolved feature identifier; one row per feature. |
| `is_cis_gene` | Primary modality when a cis gene is selected | Whether this row is the selected cis feature. |
| `modality` | Always | Name of the exported modality. |
| `distribution` | Always | Observation distribution used by the modality. |
| `group_{g}_alpha_y_median`, `_lower`, `_upper` | For each technical group, except multinomial | Group-specific technical effect. This is a point estimate; lower and upper repeat the median and are not credible limits. |
| `group_{g}_alpha_y_cat{k}_median`, `_lower`, `_upper` | For each group and category in multinomial data | Category-specific technical effect. These are point estimates too; lower and upper repeat the median. |
| `mu_ntc` | When available in the NTC posterior | NTC baseline parameter for the feature. |
| `o_y` | When available in the NTC posterior | NTC overdispersion parameter for the feature. |

For the primary modality, the selected cis gene may be appended as a row
when its technical fit is available. Its alpha value is exported in the
`group_{g}_alpha_y_*` columns.

### Cis guide summary

The guide-level columns depend on the guide-assignment mode. `n_cells` counts
cells in that row's group; `raw_counts_median` is the median raw cis-gene
count across those cells.

| Column | Single-guide mode | High-MOI mode | Meaning |
| --- | --- | --- | --- |
| `guide_used` | Yes | — | Guide identity used for fitting; includes configured guide covariates and is the row key when guides are split by covariates. |
| `guide` | Yes | Yes | Guide identifier. In single-guide mode, it may repeat across `guide_used` rows. |
| `target` | Yes | — | Target classification for the guide row. |
| `targets` | — | Yes | Comma-separated target set for the guide. |
| `n_cells` | Yes | Yes | Number of cells represented by the guide row. |
| `x_true_median`, `x_true_lower`, `x_true_upper` | Yes | — | Posterior summary of the per-draw median `x_true` across the guide's cells. |
| `x_eff_g_median`, `x_eff_g_lower`, `x_eff_g_upper` | When available | Yes | Posterior summary of guide-level effective expression. |
| `sigma_eff_median` | When available | Yes | Posterior median of guide-level expression uncertainty. |
| `raw_counts_median` | Yes | Yes | Median raw cis-gene counts across the guide's cells. |
| `{guide_covariate}` | Configured guide covariates found in cell metadata | — | Covariate value associated with the row. Each covariate is exported under its original column name. |
| `x_ntc` | When the baseline is resolved or passed as an argument | When resolved | NTC baseline from the technical fit; reference only. |
| `x_ntc_matched` | When NTC cells are available | When NTC cells are available | Median fitted `x_true` among NTC cells; a cell-level reference. |
| `x_true_ntc_matched` | When NTC guide rows are available | — | Median `x_true_median` among NTC guide rows; the reference for guide-level `x_true` log2FC. |
| `x_eff_g_ntc_matched` | When available NTC guide rows have `x_eff_g` | When NTC guides have `x_eff_g` | Median `x_eff_g_median` among NTC guide rows; the reference for guide-level `x_eff_g` log2FC. |
| `log2fc_x_true_median`, `_lower`, `_upper` | When `x_true_ntc_matched` is available | — | Guide-level `x_true` log2FC relative to the matched NTC guide reference. |
| `log2fc_x_eff_g_median`, `_lower`, `_upper` | When `x_eff_g_ntc_matched` is available | When `x_eff_g_ntc_matched` is available | Guide-level `x_eff_g` log2FC relative to the matched NTC guide reference. |

The guide-level NTC references are medians across NTC guide rows, not
cell-weighted summaries. In single-guide mode, `x_true_lower` and
`x_true_upper` are approximate when the cis fit was loaded in lean mode:
they are aggregated from per-cell bounds rather than recomputed from full
posterior draws.

### Cis cell summary

The cell-level file contains one row per cell.

| Column | When present | Meaning |
| --- | --- | --- |
| `cell` | Always | Cell barcode. |
| `target` | Always | Cell target classification. |
| `guide`, `guide_used` | Single-guide mode | Guide assignment; `guide_used` retains the covariate-aware row identity. |
| `{guide_covariate}` | Single-guide mode, when configured and available | Covariate value from cell metadata, under its original column name. |
| `technical_group_code` | When present in cell metadata | Encoded technical group for the cell. |
| `x_true_median`, `x_true_lower`, `x_true_upper` | Always | Cell-level fitted expression median and interval. The median is the model's per-cell point estimate. |
| `raw_counts` | Always | Raw cis-gene count for the cell. |
| `x_ntc` | When the baseline is resolved or passed as an argument | Technical-fit NTC baseline; reference only. |
| `x_ntc_matched` | When NTC cells are available | Median fitted `x_true` among NTC cells. |
| `log2fc_x_true_median`, `_lower`, `_upper` | When `x_ntc_matched` is available | Cell-level `x_true` log2FC relative to the matched NTC-cell reference. |

### Trans summary: identifiers and fit metadata

| Column | When present | Meaning |
| --- | --- | --- |
| `feature` | Always | Resolved feature identifier; one row per fitted feature. |
| `modality` | Always | Name of the exported modality. |
| `distribution` | Always | Observation distribution. |
| `function_type` | Always | Trans function used for the fit. The full parameter references below cover `single_hill` and `additive_hill`; `nested_hill` does not currently have an equivalent complete summary schema. |
| `x_obs_min`, `x_obs_max` | When cis-expression values are available | Minimum and maximum fitted cis-expression values used as the observed range. |
| `x_ntc` | When available | Technical-fit NTC baseline for the cis feature. |
| `x_ntc_matched` | When NTC cells and cis-expression values are available | Median fitted cis expression among NTC cells; used as the x reference for log2FC calculations. |
| `y_ntc` | When available | Technical-fit NTC baseline for this trans feature. |
| `{feature metadata column}` | When feature metadata is attached | Additional feature annotations copied from the modality's feature metadata. Names depend on the supplied metadata. |

The trans parameter families below use `_median`, `_lower`, and `_upper`
suffixes for the posterior median and 95% interval. For the aliases
`K_a`/`EC50_a` and `K_b`/`EC50_b`, both names refer to the same half-max
parameter.

### Trans summary: Hill parameters

| Columns | Function | Meaning |
| --- | --- | --- |
| `A_median`, `A_lower`, `A_upper` | Both | Baseline/intercept of the fitted curve. |
| `Vmax_a_*`, `K_a_*`, `n_a_*` | Both | Component A magnitude, half-max point, and Hill coefficient. |
| `EC50_a_*` | `additive_hill` | Alias for `K_a_*`. |
| `alpha_*` | Both | Component A weight. If the fit has no sampled weight parameter, the exporter uses a weight of 1. |
| `Vmax_b_*`, `K_b_*`, `EC50_b_*`, `n_b_*`, `beta_*` | `additive_hill` | Component B magnitude, half-max point, and weight; `K_b` and `EC50_b` are aliases. |
| `pi_y_*` | When present in the posterior | Sparsity weight. |
| `n_a_abs_*` | `single_hill` when `compute_inflection=True` | Posterior summary of the absolute Hill coefficient, used for the inflection calculation. |

For multinomial modalities, category-level parameter families are also
exported. The `{k}` index identifies a fitted category:

- `A_cat{k}_*` and `A_K_*`: category baselines and the residual-category
  baseline, respectively.
- `alpha_cat{k}_*` and `beta_cat{k}_*`: category-specific component weights
  when present.
- `Vmax_a_cat{k}_*`, `K_a_cat{k}_*`, `n_a_cat{k}_*`, and, for
  `additive_hill`, `Vmax_b_cat{k}_*`, `K_b_cat{k}_*`, `n_b_cat{k}_*`:
  category-specific Hill parameters.

For multinomial fits, the scalar derived-effect and classification columns
described below are omitted; they are not meaningful for the category-vector
curves.

### Trans summary: dependence, uncertainty, and dispersion

| Column | When present | Meaning |
| --- | --- | --- |
| `fdr_alpha` | `single_hill` and `additive_hill` | Bayesian FDR/q-value for component A. |
| `fdr_beta` | `single_hill` and `additive_hill` | Bayesian FDR/q-value for component B; `NaN` for `single_hill`. |
| `is_dependent` | `single_hill` and `additive_hill` | Whether at least one component passes the FDR threshold and its Hill-coefficient interval excludes zero. |
| `fit_type` | `single_hill` and `additive_hill` | `additive_hill`, `single_hill`, or `not_dependent`, based on active components. |
| `which_active` | `single_hill` and `additive_hill` | Active component label: `a`, `b`, `both`, or missing when neither is active. |
| `classification` | Non-multinomial `additive_hill` | Shape classification such as `single_positive`, `single_negative`, `additive_positive`, `additive_negative`, `non_monotonic_min`, `non_monotonic_max`, or `flat`. |
| `phi_y_median`, `_lower`, `_upper` | When trans posterior `o_y` is available | Trans overdispersion, calculated as `1 / o_y**2`. |
| `o_y_median`, `_lower`, `_upper` | When trans posterior `o_y` is available | Trans posterior overdispersion parameter. |
| `o_y_ntc_median` | When NTC posterior `o_y` is available | NTC-fit overdispersion median. |
| `group_{g}_alpha_y_median` | When technical group effects are available | NTC technical effect for group `g`; this is a point estimate. |

When regularization is disabled, the FDR and activity columns remain in the
table but are `NaN`, because component gates were not fit.

### Trans summary: curve ranges, roots, and inflection points

| Column family | When present | Meaning |
| --- | --- | --- |
| `observed_log2fc`, `observed_log2fc_lower`, `observed_log2fc_upper` | Non-binomial distributions when log2FC quantities can be computed | Fitted y-effect range across the observed cis-expression range. |
| `full_log2fc_median`, `full_log2fc_lower`, `full_log2fc_upper` | Non-binomial distributions when log2FC quantities can be computed | Fitted y-effect range over the theoretical cis-expression range. |
| `observed_delta_p`, `observed_delta_p_lower`, `observed_delta_p_upper` | Binomial distributions when log2FC quantities can be computed | Probability-difference range across the observed cis-expression range. |
| `full_delta_p_median`, `full_delta_p_lower`, `full_delta_p_upper` | Binomial distributions when log2FC quantities can be computed | Probability-difference range over the theoretical cis-expression range. |
| `inflection_a_median`, `_lower`, `_upper`; `inflection_b_median`, `_lower`, `_upper` | When `compute_inflection=True`; component B applies to `additive_hill` | Inflection-point estimates for each component. |
| `n_first_deriv_roots`, `n_second_deriv_roots`, `n_third_deriv_roots` | Non-multinomial `additive_hill`; `single_hill` when derivative-root computation is enabled | Number of roots of the first, second, and third derivatives over the searched x range. |
| `first_deriv_roots_median`, `second_deriv_roots_median`, `third_deriv_roots_median` | Same as the root counts | Semicolon-separated x positions for the derivative roots; empty results are missing values. |

With `compute_log2fc_params=True` and usable NTC references, additional
columns may include `log2fc_at_u0` (effect at the NTC x reference),
`EC50_a_log2fc` and `EC50_b_log2fc` (additive component half-max positions
relative to the x reference), `K_a_log2fc` (single-Hill half-max position),
`A_log2fc` (non-binomial baseline relative to `y_ntc`), and
`A_delta_p` (binomial baseline difference from `y_ntc`). When inflection
points are enabled, their log2FC-space counterparts are
`inflection_a_log2fc_*` and, for additive fits, `inflection_b_log2fc_*`.

If derivative-root computation is also enabled and the required references
are available, the export may include `first_deriv_roots_log2fc_median`,
`second_deriv_roots_log2fc_median`, and
`third_deriv_roots_log2fc_median`; binomial additive fits use the corresponding
`*_delta_p_median` names. Additive fits also include derivatives at the NTC
reference: `dg_du_at_u0`, `d2g_du2_at_u0`, and `d3g_du3_at_u0`, each with
`_lower`/`_upper` bounds for non-binomial distributions; binomial fits instead
use `delta_p_at_u0` and `dp_du_at_u0`, `d2p_du2_at_u0`, and `d3p_du3_at_u0`
with bounds.

When `compute_lfc_ci=False`, effect-range interval bounds use the point
estimate rather than posterior-draw quantiles. This setting does not remove
the parameter intervals.

### Columns added by `add_y_at_x_log2fc()`

For each supplied x log2FC value, the value is converted into a column tag:
`-1` becomes `xm1`, `0.5` becomes `xp0p5`, and negative/positive infinity
become `xminf`/`xpinf`.

| Column family | Distribution | Meaning |
| --- | --- | --- |
| `y_log2fc_at_{tag}_median`, `_lower`, `_upper` | Negative binomial | Change in log2 y relative to the fitted curve's own value at the NTC x reference. |
| `y_diff_at_{tag}_median`, `_lower`, `_upper` | Normal or Student-t | Change in y relative to the fitted curve's own value at the NTC x reference. |
| `delta_p_at_{tag}_median`, `_lower`, `_upper` | Binomial | Change in probability relative to the fitted curve's own value at the NTC x reference. |
| `x_log2fc_{tag}_extrapolated` | When observed x bounds are available; always for infinite x changes | Whether the requested x lies outside the observed x range. |
| `y_at_x_log2fc_x_ref_source` | Always after this method runs | `cis_draws` when the full cis posterior supplies per-draw references; otherwise `x_ntc_matched`. |

When dependency gating is available, not-dependent features receive zero
effects without evaluating the curve. If gating is unavailable, all features
are evaluated. This method does not support multinomial modalities.
