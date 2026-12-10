# bayesDREAM Trans Fitting Guide

This guide explains the `fit_trans()` method, which models how trans genes (or features) respond as a function of cis gene expression.

## Overview

The trans fitting step models downstream effects of perturbations by fitting dose-response functions between the cis feature (e.g., GFI1B expression) and trans features (e.g., other genes, ATAC peaks, splice junctions).

### Three-Step Pipeline

1. **fit_ntc()**: Model technical variation in NTC cells; estimate
   technical-group effects (`alpha_y`) and feature-level overdispersion.
2. **fit_cis()**: Model direct effects on the cis feature → estimate `x_true` (true cis expression per cell)
3. **fit_trans()**: Model trans features as functions of `x_true` → discover dose-response relationships

## Choose the data distribution

The modality's distribution determines the observation model and which inputs
`fit_trans()` needs. It is normally detected from the modality; leave
`distribution=None` unless you have a specific reason to override it.

| Distribution | Data | Inputs needed by `fit_trans()` |
|---|---|---|
| `negbinom` | Non-negative counts, such as gene or transcript counts | A valid `sum_factor_col` in that modality's `sum_factors` table |
| `binomial` | Success counts and their total denominators, such as exon inclusion counts | A denominator (usually stored on the modality) and `min_denominator` |
| `multinomial` | Counts across categories, such as donor/acceptor usage | `min_denominator`; the category counts supply their own totals |
| `normal` | Continuous values, including negative values | No size-factor column |
| `studentt` | Continuous values when a heavy-tailed likelihood is useful | No size-factor column |

`min_denominator` is required for both binomial and multinomial fits. For
binomial data, the denominator is usually attached to the modality and is
detected automatically; you can also pass it explicitly. Use
`min_denominator=0` to disable the coverage filter, or choose a threshold
appropriate for the data.

Technical-group effects are applied on the scale appropriate to the
distribution: multiplicatively for negative-binomial counts, on the logit
scale for binomial data, on category log-probabilities for multinomial data,
and additively for normal and Student-t data. If `technical_group_code` is
present, fit NTC technical effects for each modality you plan to analyze.
Without technical groups, trans fitting proceeds without group correction.

For negative-binomial data, `sum_factor_col` names a column in the selected
modality's `sum_factors` table, not a universal model-wide size factor. The
primary modality's `refit_sumfactor()` creates `sum_factor_refit` for that
modality only; do not assume that column is appropriate or available for other
modalities.

---

## Function Types

`fit_trans()` supports three dose-response shapes. The default is
`single_hill`; choose `additive_hill` or `nested_hill` explicitly when you
want a more flexible curve.

### 1. Single Hill Function (`single_hill`)

Uses one Hill component:

\[
y(x) = A + \alpha V_{\max,a}
\frac{x^{n_a}}{K_a^{n_a} + x^{n_a}}.
\]

The sign of the Hill coefficient `n_a` determines whether the curve rises or
falls with increasing cis expression. `A` is the baseline, `Vmax_a` scales
the Hill component, and `K_a` is its half-maximal input level.

**Example:**

```python
model.fit_trans(
    function_type='single_hill',
    modality_name='gene',
    sum_factor_col='sum_factor_refit',  # Required for negative-binomial data.
)
```

### 2. Additive Hill Function (`additive_hill`)

Adds two Hill components:

\[
y(x) = A
+ \alpha V_{\max,a}\frac{x^{n_a}}{K_a^{n_a} + x^{n_a}}
+ \beta V_{\max,b}\frac{x^{n_b}}{K_b^{n_b} + x^{n_b}}.
\]

Each component has its own amplitude (`Vmax_a` or `Vmax_b`), half-maximal
level (`K_a` or `K_b`), and signed Hill coefficient (`n_a` or `n_b`). The
signs of the coefficients—not the names of the components—determine their
directions, so the two components can combine into a non-monotonic response.

**Example:**

```python
model.fit_trans(
    function_type='additive_hill',
    modality_name='gene',
    sum_factor_col='sum_factor_refit',  # Required for negative-binomial data.
)
```

### 3. Nested Hill Function (`nested_hill`)

Feeds one Hill component into a second:

\[
H_a(x) = V_{\max,a}\frac{x^{n_a}}{K_a^{n_a} + x^{n_a}},
\qquad
y(x) = A + \alpha V_{\max,b}
\frac{H_a(x)^{n_b}}{K_b^{n_b} + H_a(x)^{n_b}}.
\]

Use it when the response is expected to depend on two sequential dose-response
relationships. As with the other forms, check that the observed cis-expression
range supports the extra flexibility.

`alpha` and `beta` are sparsity gates, not amplitudes. In `single_hill`,
`alpha` gates the curve; in `additive_hill`, `alpha` and `beta` gate the two
components. In `nested_hill`, `alpha` gates the nested curve. With the default
`regularise=True`, the model learns whether the gated response is active.
Setting `regularise=False` fixes the gates to one. For `additive_hill` and
`nested_hill`, `warmup=True` (the default) first fits a `single_hill` phase
before fitting the requested function.

## Common `fit_trans()` options

```python
model.fit_trans(
    modality_name=None,          # Primary modality by default.
    function_type="single_hill", # Default function.
    sum_factor_col="sum_factor_refit",  # Example for negative-binomial data.
    x_level="cell",
    x_uncertainty="sample",
)
```

For other negative-binomial modalities, use a size-factor column available on
that modality. Omit `sum_factor_col` for distributions that do not use size
factors.

Other useful options:

- `distribution=None`: infer it from the selected modality.
- `denominator=None`: use the modality's denominator when available (for
  binomial data).
- `min_denominator`: required for binomial and multinomial data; controls
  minimum coverage.
- `lr=None`: use the fitter's default learning rate.
- `niters=None`: defaults to 100,000 for most distributions and 200,000 for
  multinomial. For additive and nested fits, this is the Phase 2 iteration
  count; warmup adds steps.
- `nsamples=1000`: posterior draws generated after fitting.
- `regularise=True`: use sparsity gates for Hill components. With
  `regularise=False`, the gates and their coupling penalty are disabled, so
  gate-based dependence/FDR fields in the trans summary are not available.
- `minibatch_size`: batches posterior predictive sampling to reduce peak
  memory use; it does not minibatch the SVI training data.

For the full set of parameters, including checkpoint and prior controls, see
the [`fit_trans()` API reference](API_REFERENCE.md).

## Propagating x_true Uncertainty (`x_level`, `x_uncertainty`)

By default, each trans-fitting step uses a draw from the cis posterior rather
than treating a single per-cell `x_true` estimate as exact. This carries
uncertainty in cis expression into the trans fit. The sampled x values remain
fixed inputs to the trans model; trans observations do not update the cis
posterior.

| Argument | Options | Default | What it controls |
|---|---|---|---|
| `x_level` | `'cell'`, `'guide'` | `'cell'` | Use per-cell `x_true`, or a guide-level expectation. |
| `x_uncertainty` | `'sample'`, `'median'` | `'sample'` | Use cis-posterior draws, or treat a point estimate as exact. |
| `x_draws_per_step` | Positive integer | `1` | Average this many cis draws per SVI update when sampling. |

The recommended setting is `x_level='cell', x_uncertainty='sample'`. It
requires the full, non-lean `posterior_samples_cis` from `fit_cis()` or
`load_cis_fit()`. The draws must agree with `model.x_true`; stale or
inconsistent draws raise an error rather than falling back.

Use `x_uncertainty='median'` only when you intentionally want to treat a
point estimate as exact—for example, when `x_true` was set manually and no cis
posterior is available. For `x_level='cell'`, this mode uses `model.x_true`
without requiring posterior draws. `x_level='guide'` derives its values from
guide-level posterior samples, so it still requires a full cis posterior.
Guide-level x removes within-guide cell variation and is generally not
recommended. It is also incompatible with `permute_x_true()`; use
`x_level='cell'` when permuting.

When sampling, the training objective averages over cis-posterior draws. The
prior setup and final posterior predictive use a point estimate (the posterior
median when draws are available). The chosen x settings are saved with the
trans fit in `trans_x_input`.

```python
model.fit_trans(
    sum_factor_col="sum_factor_refit",  # For negative-binomial data.
    function_type="additive_hill",
    x_level="cell",
    x_uncertainty="sample",
    x_draws_per_step=4,
)
```

## Excluding Genes Before Fitting

Call `model.exclude_trans_genes()` before `fit_trans()` to permanently drop
features from a modality (typically the primary `'gene'` modality). Any
combination of three criteria can be given; a feature is dropped if it
matches ANY of them:

```python
# 1. Named features
model.exclude_trans_genes(genes=['MALAT1', 'XIST'])

# 2. feature_meta selection (pandas DataFrame.eval() syntax)
model.exclude_trans_genes(feature_query='protein_coding == False')

# 3. Low NTC expression (requires fit_ntc() to have been run first)
model.exclude_trans_genes(min_log2_mu_ntc=-4)

# Criteria combine freely in one call
model.exclude_trans_genes(
    genes=['MALAT1'],
    feature_query='protein_coding == False',
    min_log2_mu_ntc=-4,
)
```

`alpha_y_prefit_mult`/`alpha_y_prefit_add` and `posterior_samples_ntc` already
stored on the modality are trimmed to match, so `fit_trans()` (and, if called
again, `fit_ntc()`) sees a consistent, reduced feature set. If the modality
already has `posterior_samples_trans` from a previous `fit_trans()` call, it
is dropped with a warning since it would no longer match the reduced feature
count — re-run `fit_trans()` afterward.

## Complete Workflow Example

### Step-by-Step Trans Fitting

```python
from bayesDREAM import bayesDREAM
import pandas as pd

# Load data
meta = pd.read_csv('meta.csv')
gene_counts = pd.read_csv('gene_counts.csv', index_col=0)

# Initialize model
model = bayesDREAM(
    meta=meta,
    counts=gene_counts,
    cis_gene='GFI1B',
    output_dir='./output',
    label='gfi1b_screen'
)

# Step 1: Technical fitting (NTC cells only)
model.set_technical_groups(['cell_line'])
model.fit_ntc()

# Step 2: Adjust sum factors for guide-level effects
model.adjust_ntc_sum_factor(
    sum_factor_col_old='sum_factor',
    sum_factor_col_adj='sum_factor_adj',
    covariates=['cell_line']
)

# Step 3: Cis fitting
model.fit_cis(
    sum_factor_col='sum_factor_adj',
    technical_covariates=['cell_line']
)

# Step 4: Remove cis gene contribution from sum factors
model.refit_sumfactor(
    sum_factor_col_old='sum_factor_adj',
    sum_factor_col_refit='sum_factor_refit',
    covariates=['cell_line']
)

# Step 5: Trans fitting
model.fit_trans(
    sum_factor_col='sum_factor_refit',
    function_type='additive_hill',
    modality_name='gene',
    lr=1e-3,
    niters=100_000,
    nsamples=1000
)

# Save the fitted trans posterior.
model.save_trans_fit()
```

### Multi-Modal Trans Fitting

`fit_trans()` fits the primary modality by default. To fit another modality,
pass its name explicitly. If technical groups are configured, run
`fit_ntc(modality_name=...)` for each modality before fitting it; the model
requires that modality's technical fit.

The normalization requirements depend on the modality's distribution:

- For `binomial` and `multinomial` data, pass `min_denominator`. A binomial
  modality also needs its denominator.
- For `normal` and `studentt`, no size-factor column is used.
- For a secondary `negbinom` modality, provide a cell-indexed
  `sum_factors` table with an appropriate size-factor column. The
  `sum_factor_refit` created by `refit_sumfactor()` belongs to the primary
  modality and is not automatically created for secondary modalities.

For example, after preparing a multinomial splicing modality and fitting its
NTC technical effects:

```python
model.fit_ntc(modality_name="splicing_donor")
model.fit_trans(
    modality_name="splicing_donor",
    function_type="additive_hill",
    min_denominator=3,
)
model.save_trans_fit(modalities=["splicing_donor"])
```

### Comparing Function Types

```python
# Fit with different function types to compare
function_types = ['additive_hill', 'single_hill']

for func_type in function_types:
    print(f"Fitting with {func_type}...")
    model.fit_trans(
        sum_factor_col='sum_factor_refit',
        function_type=func_type,
        modality_name='gene'
    )
    model.save_trans_fit(
        output_dir=f'./output/trans_{func_type}',
        modalities=['gene'],
    )

    # Plot before fitting the next function, which replaces the in-memory fit.
    for gene in ['TET2', 'MYB', 'NFE2']:
        model.plot_xy_data(
            feature=gene,
            show_hill_function=True,
            title=f'{gene} - {func_type}'
        )
```

## Accessing Trans Fitting Results

Each modality stores its own trans posterior. The model-level
`posterior_samples_trans` property is an alias for the primary modality only:

```python
gene_posterior = model.posterior_samples_trans
splicing_posterior = model.get_modality(
    "splicing_donor"
).posterior_samples_trans
```

For Hill fits, posterior keys depend on `function_type` and distribution:

| Parameter | Meaning |
|---|---|
| `A` | Baseline response: size-factor-normalized expression, probability, or continuous value, depending on distribution |
| `Vmax_a`, `Vmax_b` | Component amplitudes |
| `K_a`, `K_b` | Half-maximal input levels; for nested component B, the input is component A's output |
| `n_a`, `n_b` | Signed Hill coefficients that influence whether a component rises or falls |
| `alpha`, `beta` | Sparsity gates; `beta` gates the second additive component |

`additive_hill` and `nested_hill` include component B parameters; a
`single_hill` fit does not. Multinomial parameters also have a category axis.
These are response-scale parameters—not all are log2 fold-changes—and their
shapes vary by distribution. For example, posterior samples for a
negative-binomial gene fit have a sample axis and a feature axis.

```python
# Example: summarize the baseline posterior for a negative-binomial gene fit.
import torch

baseline_mean = gene_posterior["A"].mean(dim=0)

# 95% credible interval for the baseline
baseline_lower = torch.quantile(gene_posterior["A"], 0.025, dim=0)
baseline_upper = torch.quantile(gene_posterior["A"], 0.975, dim=0)
```

### Summarize effects and dependence

Do not threshold `A` as if it were a log2 fold-change: it is the baseline
response. Use `save_trans_summary()` for feature-level effect estimates,
credible intervals, and (when `regularise=True`) gate-based dependence/FDR
summaries. The summary includes effect sizes over the observed cis-expression
range; it also reports whether a feature's response is supported by the fit.

For a response at a chosen cis-expression change, first save the trans
summary, then call `add_y_at_x_log2fc()`. For example, `x_log2fc=1` evaluates
the fitted response when cis expression is doubled relative to the NTC
reference. The resulting effect is distribution-specific (for example,
log2-change for negative-binomial data and probability difference for
binomial data); multinomial modalities are not supported by this helper.

## Advanced Usage

### Custom Convergence Settings

```python
# For a difficult fit, adjust the optimizer and run length.
model.fit_trans(
    sum_factor_col='sum_factor_refit',
    function_type='additive_hill',
    lr=5e-4,  # Lower learning rate
    niters=200_000,  # Phase 2 steps; warmup adds steps.
    alpha_ewma=0.01  # Smoother ELBO history.
)
```

There is no supported `tolerance` setting for `fit_trans()`. `niters` sets
the number of fitting steps; convergence is not guaranteed by choosing a
particular iteration count.

### Memory Management for Large Datasets

```python
# Batch posterior predictive sampling to reduce its peak memory use.
model.fit_trans(
    sum_factor_col='sum_factor_refit',
    function_type='additive_hill',
    nsamples=500,
    minibatch_size=100,
)
```

`minibatch_size` affects posterior predictive sampling, not the SVI training
data. Reducing `nsamples` returns fewer posterior draws; it does not reduce
the memory required by the training loop. If training itself runs out of
memory, try fitting a smaller feature set or using CPU.

## Interpretation Guidelines

The curve parameters are on the response scale of the selected distribution.
For example, `A` is a size-factor-normalized expression baseline for
negative-binomial data, a baseline probability for binomial data, and a
baseline continuous value for normal or Student-t data. It is not a log2
fold-change.

Use the trans summary for feature-level effects and dependence calls. The
reported effect-size interval depends on the distribution and on whether it
covers the observed or theoretical cis-expression range. Be cautious about
interpreting a curve beyond the range of cis expression observed in the data.

## Troubleshooting

### Convergence Issues

**Symptom**: The loss remains unstable or the fitted curves are not reproducible.

**Solutions**:
1. Lower learning rate: `lr=5e-4` or `lr=1e-4`
2. Increase iterations: `niters=200_000`
3. Check data quality and the cis fit; inspect the cis-expression range and
   the fitted curves.

### Unexpected Parameter Values

**Symptom**: Curve parameters or effect estimates seem implausible.

**Solutions**:
1. Confirm that the selected modality has the appropriate technical fit and,
   for negative-binomial data, a valid size-factor column.
2. Check that the input counts or measurements are on the scale expected by
   the modality; do not log-transform data that the distribution expects as
   raw counts.
3. Check the observed cis-expression range and whether the chosen function is
   supported by that range.
4. Compare a simpler `single_hill` fit with `additive_hill` or `nested_hill`
   if the biological question and data support it.

### Memory Errors

**Symptom**: Out of memory during fitting or sampling

**Solutions**:
1. If memory peaks during posterior sampling, reduce `nsamples` or set
   `minibatch_size` to batch that stage.
2. Use CPU instead of GPU: `device='cpu'` in initialization.
3. If memory peaks during training, fit a smaller feature set; posterior
   sampling options do not reduce training memory.

## Best Practices

1. **Use the right normalization for the modality.** For negative-binomial
   data, pass a valid size-factor column; `sum_factor_refit` is specific to
   the primary modality.
2. **Propagate cis uncertainty.** Keep the recommended
   `x_level='cell', x_uncertainty='sample'` unless you have a reason to use a
   point estimate or guide-level x.
3. **Start with a function that matches the question.** `single_hill` is the
   default; use `additive_hill` or `nested_hill` when the data and biological
   question justify the additional flexibility.
4. **Inspect the fit.** Review loss history, trans summaries, and fitted
   curves; do not interpret a parameter without considering its scale and
   posterior uncertainty.
5. **Fit and save modalities separately.** Run technical fitting for each
   modality that uses technical-group correction, and save the results after
   each fit.

## Related Documentation

- **[API_REFERENCE.md](API_REFERENCE.md)** - Complete API documentation
- **[QUICKSTART_MULTIMODAL.md](QUICKSTART_MULTIMODAL.md)** - Quick start guide
- **[SUMMARY_EXPORT_GUIDE.md](SUMMARY_EXPORT_GUIDE.md)** - Feature-wise effect summaries and plots
- **[HILL_FUNCTION_PRIORS.md](HILL_FUNCTION_PRIORS.md)** - Hill-function prior details
- **[BAYESIAN_FDR.md](BAYESIAN_FDR.md)** - Dependence and false-discovery summaries
- **[FIT_TRANS_DESIGN_DECISIONS.md](FIT_TRANS_DESIGN_DECISIONS.md)** - Trans-model design notes
- **[DATA_ACCESS.md](DATA_ACCESS.md)** - Accessing posterior samples
- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Trans fitting implementation details
