# Loading prepared splicing data

bayesDREAM does not calculate splice-junction counts, PSI values, or
donor/acceptor usage from sequencing data. Prepare those measurements
upstream, then add them to a `bayesDREAM` model with
[`add_custom_modality()`](API_REFERENCE.md).

This guide explains the expected array layouts, cell alignment, and example
loaders for binomial and multinomial splicing data. The loaders below are
example code for your analysis script; they are **not** included in the
bayesDREAM package. The example directory structure is a convenient
convention, not a required input format. The optional `manifest.json` is not
read by these examples.

## Choose a data representation

Use the distribution that matches how each observation was prepared:

| Prepared measurement | Distribution | Counts passed to bayesDREAM | Denominator |
|---|---|---|---|
| Junction or event inclusion counts | `binomial` | Numerator counts, 2D: features × cells | Matching total/eligible counts, same shape |
| Donor/acceptor choice counts | `multinomial` | Counts, 3D: sites × cells × categories | None |

For binomial data, pass **counts**, not precomputed proportions: the model
uses both numerator and denominator. For multinomial data, the last axis
contains the categories for each site. Pad sites with fewer categories with
zeros so the data form a rectangular 3D array.

Typical prepared event types include:

| Type | Distribution | Example interpretation |
|---|---|---|
| `sj` | `binomial` | Junction reads relative to eligible gene-level reads |
| `exon_skip` | `binomial` | Inclusion reads relative to total informative reads |
| `intron_retention` | `binomial` | Intron-supporting reads relative to eligible reads |
| `donor_efficiency`, `acceptor_efficiency` | `binomial` | Site-supporting reads relative to regional reads |
| `donor_choice`, `acceptor_choice` | `multinomial` | Choice counts across acceptors or donors |

The correct denominator depends on how the measurement was generated.
Confirm that the numerator never exceeds its denominator and that both
matrices have matching features, cells, and ordering.

## Prepare the model and files

Create the model with the cell metadata and a negative-binomial primary
count modality, usually gene expression. The model's cell IDs are the
reference for aligning each splicing input. Add splicing modalities after
initializing the model.

```python
import pandas as pd
from bayesDREAM import bayesDREAM

meta = pd.read_csv("cell_metadata.csv")
gene_counts = pd.read_csv("gene_counts.csv", index_col=0)

model = bayesDREAM(
    meta=meta,
    counts=gene_counts,
    cis_gene="GFI1B",
    output_dir="./results",
    label="splicing_run",
)
```

In the examples below, files use this layout:

```text
loader_inputs/
├── sj/
│   ├── cell_meta.tsv.gz       # One cell ID per column in counts.npz
│   ├── feature_meta.tsv.gz    # One row per junction feature
│   ├── counts.npz             # Sparse numerator matrix: features × cells
│   └── denominator.npz        # Sparse denominator matrix: same shape
└── donor_choice/
    ├── cell_meta.tsv.gz
    ├── feature_meta.tsv.gz    # Includes row_start, row_end, n_categories
    └── counts.npz             # Sparse flattened category rows × cells
```

The code assumes the cell ID column is named `cell`. Set `CELL_COL` to your
column name if it differs. Each `counts.npz` must have columns in the same
order as `cell_meta.tsv.gz`; each feature metadata table must match the
corresponding count rows (for flattened multinomial data, see below).

## Reusable loading helpers

These helpers read SciPy sparse `.npz` matrices and align the cell axis to
the model. Missing cells are **excluded from that modality** rather than
filled with zeros, to avoid treating unmeasured cells as zero splicing
counts. Extra file cells not in the model are dropped. A warning reports
these differences; check that each modality still has suitable NTC cells
for every technical group you plan to fit.

```python
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import sparse


def load_matrix(path):
    """Load a SciPy sparse .npz matrix or a dense .npy matrix."""
    path = Path(path)
    if path.suffix == ".npz":
        return sparse.load_npz(path).toarray()
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    raise ValueError(f"Expected a SciPy .npz or NumPy .npy file, got {path}")


def align_cells(counts, file_cells, model_cells):
    """Return counts in model-cell order, restricted to cells present in both."""
    if len(set(file_cells)) != len(file_cells):
        raise ValueError("Cell IDs in the modality file must be unique.")
    if len(set(model_cells)) != len(model_cells):
        raise ValueError("Cell IDs in the model must be unique.")
    if counts.ndim not in (2, 3) or counts.shape[1] != len(file_cells):
        raise ValueError(
            f"Expected cells on axis 1 and {len(file_cells)} file cells; "
            f"got counts shape {counts.shape}."
        )

    file_index = {cell: i for i, cell in enumerate(file_cells)}
    kept_cells = [cell for cell in model_cells if cell in file_index]
    missing = len(model_cells) - len(kept_cells)
    extra = len(file_cells) - sum(cell in set(model_cells) for cell in file_cells)
    if missing or extra:
        warnings.warn(
            f"Cell alignment for modality: {missing} model cell(s) absent "
            f"from file; {extra} file cell(s) absent from model. "
            "The modality will use only cells present in both."
        )
    if not kept_cells:
        raise ValueError("No cells are shared by the model and modality data.")

    indices = [file_index[cell] for cell in kept_cells]
    return counts[:, indices, ...], kept_cells


def read_cells(type_dir, cell_col="cell"):
    """Read the cell IDs in the same order used by the count matrix."""
    cells = pd.read_csv(
        Path(type_dir) / "cell_meta.tsv.gz", sep="\t"
    )[cell_col].tolist()
    if len(set(cells)) != len(cells):
        raise ValueError(f"Cell IDs in {type_dir}/cell_meta.tsv.gz must be unique.")
    return cells
```

For dense matrices saved with `numpy.save`, use `.npy`. Do not rename a dense
`.npz` archive to look like a SciPy sparse matrix; if your data are stored in
a dense `.npz` archive, load the intended named array with `numpy.load()`
instead.

## Load a binomial type

A binomial input has one numerator and one denominator value per feature and
cell. Both arrays must have shape `(features, file_cells)`. The feature
metadata has one row per feature, in the same order as the arrays.

The following helper expects an externally prepared denominator. This is the
most explicit option and works whether or not a gene is present in the
primary modality:

```python
def add_binomial_type(
    model,
    base_dir,
    type_name,
    name_prefix="splicing",
    cell_col="cell",
):
    type_dir = Path(base_dir) / type_name
    file_cells = read_cells(type_dir, cell_col=cell_col)
    feature_meta = pd.read_csv(
        type_dir / "feature_meta.tsv.gz", sep="\t"
    ).reset_index(drop=True)

    numerator = load_matrix(type_dir / "counts.npz")
    denominator = load_matrix(type_dir / "denominator.npz")
    if numerator.ndim != 2 or numerator.shape != denominator.shape:
        raise ValueError(
            f"{type_name}: numerator and denominator must be matching 2D arrays; "
            f"got {numerator.shape} and {denominator.shape}."
        )
    if numerator.shape[0] != len(feature_meta):
        raise ValueError(
            f"{type_name}: {numerator.shape[0]} count rows but "
            f"{len(feature_meta)} feature metadata rows."
        )

    model_cells = model.meta["cell"].tolist()
    numerator, kept_cells = align_cells(numerator, file_cells, model_cells)
    denominator, denominator_cells = align_cells(
        denominator, file_cells, model_cells
    )
    if kept_cells != denominator_cells:
        raise ValueError("Numerator and denominator cell alignment differs.")

    if "gene" not in feature_meta and "gene_for_denominator" in feature_meta:
        feature_meta["gene"] = feature_meta["gene_for_denominator"]

    name = f"{name_prefix}_{type_name}"
    model.add_custom_modality(
        name=name,
        counts=numerator,
        feature_meta=feature_meta,
        distribution="binomial",
        denominator=denominator,
        cell_names=kept_cells,
    )
    print(f"Added {name}: {numerator.shape[0]} features, {len(kept_cells)} cells")
```

Load one type:

```python
add_binomial_type(model, "loader_inputs", "sj")
add_binomial_type(model, "loader_inputs", "exon_skip")
```

### Using gene counts as a denominator

For some junction measurements, the denominator is gene expression already
in the model. This is convenient when the splicing feature metadata has a
`gene_for_denominator` column and its values match the row IDs in the
primary count matrix.

**Important:** if the primary gene is the cis feature, it is extracted into
the `cis` modality and removed from the primary modality. Consequently, it
may not be available as a row in `model.counts`. Use a saved or separately
prepared denominator if a splicing feature needs that gene or if the IDs do
not match exactly.

For a binomial type whose features all map to genes present in
`model.counts`, after aligning the numerator and feature metadata:

```python
genes = feature_meta["gene_for_denominator"].tolist()
cells = kept_cells
denominator = model.counts.loc[genes, cells].to_numpy()
```

This creates one denominator row per splicing feature; repeated gene IDs are
allowed. Confirm the result has the same shape and feature ordering as the
numerator before calling `add_custom_modality()`. If using the sample helper
above, replace the `denominator.npz` read with this lookup and use the same
`kept_cells` alignment for the numerator.

## Load a multinomial type

Multinomial input is a 3D array: `(sites, cells, categories)`. A flat sparse
matrix is a practical way to store it on disk: concatenate category rows for
each site into a 2D matrix `(total_categories, file_cells)`, then record each
site's category-row range in `feature_meta`.

Required `feature_meta` columns:

| Column | Meaning |
|---|---|
| `feature_id` | Unique ID for this donor or acceptor site |
| `row_start` | First category row for this site, inclusive |
| `row_end` | Last category row for this site, exclusive |
| `n_categories` | Number of category rows for this site (`row_end - row_start`) |

`category_labels` can contain readable labels for those categories. The
feature metadata row order defines the site order in the 3D result. Category
rows must not overlap and must cover the flattened matrix exactly once.

```python
def reconstruct_multinomial_3d(counts_2d, feature_meta):
    required = {"row_start", "row_end", "n_categories"}
    missing = required - set(feature_meta.columns)
    if missing:
        raise ValueError(f"Missing multinomial metadata columns: {sorted(missing)}")
    if counts_2d.ndim != 2:
        raise ValueError(f"Expected flattened 2D counts, got shape {counts_2d.shape}.")
    if feature_meta.empty:
        raise ValueError("Multinomial feature metadata is empty.")

    spans = []
    for row in feature_meta.itertuples(index=False):
        start, end = int(row.row_start), int(row.row_end)
        n_categories = int(row.n_categories)
        if start < 0 or end <= start or end > counts_2d.shape[0]:
            raise ValueError(f"Invalid category row range [{start}, {end}).")
        if end - start != n_categories:
            raise ValueError(
                f"row_end - row_start must equal n_categories for [{start}, {end})."
            )
        spans.append((start, end))

    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            break
        cursor = end
    if cursor != counts_2d.shape[0]:
        raise ValueError(
            "Category row ranges must be non-overlapping and cover counts.npz exactly."
        )

    max_categories = max(end - start for start, end in spans)
    counts_3d = np.zeros(
        (len(spans), counts_2d.shape[1], max_categories),
        dtype=counts_2d.dtype,
    )
    for feature_index, (start, end) in enumerate(spans):
        counts_3d[feature_index, :, : end - start] = counts_2d[start:end, :].T
    return counts_3d


def add_multinomial_type(
    model,
    base_dir,
    type_name,
    name_prefix="splicing",
    cell_col="cell",
):
    type_dir = Path(base_dir) / type_name
    file_cells = read_cells(type_dir, cell_col=cell_col)
    feature_meta = pd.read_csv(
        type_dir / "feature_meta.tsv.gz", sep="\t"
    ).reset_index(drop=True)
    counts_2d = load_matrix(type_dir / "counts.npz")
    if counts_2d.shape[1] != len(file_cells):
        raise ValueError(
            f"{type_name}: {counts_2d.shape[1]} count columns but "
            f"{len(file_cells)} cell IDs."
        )

    counts_2d, kept_cells = align_cells(
        counts_2d, file_cells, model.meta["cell"].tolist()
    )
    counts_3d = reconstruct_multinomial_3d(counts_2d, feature_meta)
    name = f"{name_prefix}_{type_name}"
    model.add_custom_modality(
        name=name,
        counts=counts_3d,
        feature_meta=feature_meta,
        distribution="multinomial",
        cell_names=kept_cells,
    )
    print(
        f"Added {name}: {counts_3d.shape[0]} sites, {len(kept_cells)} cells, "
        f"up to {counts_3d.shape[2]} categories"
    )
```

Load donor and acceptor choice data (if prepared):

```python
add_multinomial_type(model, "loader_inputs", "donor_choice")
add_multinomial_type(model, "loader_inputs", "acceptor_choice")
```

Shorter sites are padded with zeros in the category axis. A separate
observed-junction metadata table can be used to annotate category-level
details; `feature_meta` describes sites, not every category. Its
`row_start:row_end` intervals identify the corresponding category rows in
that table.

## Fit the splicing modalities

Adding data does not fit the modality. Set technical groups, run the NTC fit
for every modality you plan to model, fit the cis feature once, and then fit
trans effects separately. Binomial and multinomial trans fits require an
explicit `min_denominator` threshold; choose one based on the coverage of your
data. Use `0` to disable this filtering.

For example, after loading `splicing_sj` and `splicing_donor_choice`:

```python
model.set_technical_groups(["cell_line"])

# The primary gene modality uses its size factors.
model.fit_ntc(sum_factor_col="sum_factor")

# Binomial and multinomial modalities do not use size_factor_col.
model.fit_ntc(modality_name="splicing_sj", sum_factor_col=None)
model.fit_ntc(modality_name="splicing_donor_choice", sum_factor_col=None)

# Fit cis once; it is the shared x input for each trans fit.
model.fit_cis(sum_factor_col="sum_factor")

model.fit_trans(
    modality_name="splicing_sj",
    sum_factor_col=None,
    function_type="single_hill",
    min_denominator=3,
)
model.fit_trans(
    modality_name="splicing_donor_choice",
    sum_factor_col=None,
    function_type="single_hill",
    min_denominator=3,
)
```

`min_denominator` for multinomial data filters site/cell observations by
their total count across categories. The value `3` is an example, not a
universal recommendation. The default trans workflow samples from the cis
posterior, so run `fit_cis()` first. See the [trans fitting guide](FIT_TRANS_GUIDE.md)
for uncertainty, function, and fitting options.

## Inspect and save

```python
print(model.list_modalities())

sj = model.get_modality("splicing_sj")
print(sj.dims)
print(sj.feature_meta.head())

model.save_ntc_fit()
model.save_cis_fit()
model.save_trans_fit()
model.save_trans_summary(modality_name="splicing_sj")
```

Modality loading filters features with insufficient counts or no usable
variation. Check `list_modalities()` and each modality's `feature_meta` to
see what remains. Results are stored per modality. The model-level
`posterior_samples_trans` property refers to the primary modality; access a
secondary modality's results through `model.get_modality(name)`. See the
[data access guide](DATA_ACCESS.md), [save/load guide](SAVE_LOAD_GUIDE.md),
and [summary export guide](SUMMARY_EXPORT_GUIDE.md).

## Troubleshooting

- **No shared cells:** check that `cell_meta.tsv.gz` uses the same cell IDs
  and that the specified `cell_col` is correct. The loaders exclude absent
  cells rather than treating them as zero-count observations.
- **Wrong counts shape:** binomial counts and denominators must both be 2D
  with identical shapes. Multinomial counts must match the metadata's
  category row ranges.
- **Invalid multinomial ranges:** `row_start`/`row_end` are zero-based,
  end-exclusive row indices into the flattened count matrix. They must be
  in bounds, non-overlapping, and cover every row exactly once.
- **Missing feature annotations:** make sure `feature_meta` has one row per
  binomial feature or multinomial site. If you need gene-level lookups for
  plotting, include a `gene`, `gene_name`, or `gene_id` column.
- **Missing technical fit:** run `fit_ntc(modality_name=...)` for each
  splicing modality before `fit_trans()`.
- **Missing denominator:** binomial data require an explicit denominator
  when calling `add_custom_modality()`. Multinomial data do not use one.
- **“`min_denominator` is required”:** pass a coverage threshold to
  binomial or multinomial `fit_trans()`; use `0` to disable filtering.
