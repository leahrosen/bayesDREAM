<p align="center">
  <img src="assets/bayesDREAM-logo.svg" alt="bayesDREAM logo" width="600">
</p>

# Bayesian Dosage Response Effects Across Modalities

**BayesDREAM** is a Python package for studying how CRISPR perturbations affect a target feature and downstream measurements.
It uses Bayesian models built with PyTorch and Pyro.

## What bayesDREAM does

A typical analysis has three fitting steps:

1. **Technical fit (`fit_ntc`)** — learns technical variation from
   non-targeting control (NTC) cells.
2. **Cis fit (`fit_cis`)** — estimates the direct effect of a perturbation on
   its target feature.
3. **Trans fit (`fit_trans`)** — estimates how other features change with the
   target feature, using a dose-response curve.

Gene expression is the usual starting point. The package also supports
transcript, splicing, ATAC-seq, and custom data. The cis/trans workflow uses
the primary modality; see the guides for details on adding and fitting other
modalities.

## Get started

### 1. Install

Clone the repository and install it in your Python environment:

```bash
git clone https://github.com/leahrosen/bayesDREAM.git
cd bayesDREAM
pip install .
```

For CPU, NVIDIA GPU, AMD GPU, and HPC-specific setup, see the
[installation guide](INSTALLATION.md).

### 2. Prepare your data

For the basic single-guide workflow, you need:

- **Cell metadata** (`meta`): one row per cell, with at least `cell`, `guide`,
  `target`, and `sum_factor` columns. Include any technical grouping columns,
  such as `cell_line`. Use `ntc` as the target label for non-targeting
  controls.
- **Counts** (`counts`): a table with features (for example, genes) in rows
  and cells in columns. Its cell columns must correspond to the cell IDs in
  `meta`.

The `sum_factor` column contains the size factors used to normalize counts.
Feature metadata is optional; when supplied, it can map feature IDs to
readable gene names.

### 3. Run the three fitting steps

Load your tables, then fit the technical, cis, and trans models:

```python
import pandas as pd
from bayesDREAM import bayesDREAM

meta = pd.read_csv("cell_metadata.csv")
counts = pd.read_csv("gene_counts.csv", index_col=0)

model = bayesDREAM(
    meta=meta,
    counts=counts,
    cis_gene="GFI1B",
    output_dir="./results",
    label="my_analysis",
)

# Define batches or other technical groups before the technical fit.
model.set_technical_groups(["cell_line"])

model.fit_ntc(sum_factor_col="sum_factor")
model.adjust_ntc_sum_factor(covariates=["cell_line"])
model.fit_cis(sum_factor_col="sum_factor_adj")
model.fit_trans(
    sum_factor_col="sum_factor_adj",
    function_type="additive_hill",
)

model.save_ntc_fit()
model.save_cis_fit()
model.save_trans_fit()
```

The adjustment creates `sum_factor_adj` by accounting for guide-level
size-factor shifts relative to NTC controls. Change `"cell_line"` to a
technical grouping column in your metadata, and set `cis_gene` to the target
feature in your data. If your counts use IDs instead of gene symbols, provide
`feature_meta` to map those IDs. Model fitting can take time and memory,
especially for large datasets.

## Where to go next

- [Installation guide](INSTALLATION.md) — environment and GPU setup
- [Documentation index](docs/README.md) — browse all current guides
- [Multi-modal quick start](docs/QUICKSTART_MULTIMODAL.md) — add and work with
  other data types
- [Splicing loader guide](docs/SPLICING_LOADER_GUIDE.md) — prepare and load
  splicing data
- [High-MOI guide](docs/HIGH_MOI_GUIDE.md) — workflows with multiple guides
  per cell
- [Trans fitting guide](docs/FIT_TRANS_GUIDE.md) — dose-response functions and
  fitting choices
- [Plotting guide](docs/PLOTTING_GUIDE.md) — visualize data and fitted results
- [Data access guide](docs/DATA_ACCESS.md) — inspect fitted parameters and
  posterior samples
- [Save/load guide](docs/SAVE_LOAD_GUIDE.md) — save and resume pipeline stages
- [Summary export guide](docs/SUMMARY_EXPORT_GUIDE.md) — export results for
  downstream analysis
- [Manual API reference](docs/API_REFERENCE.md) — methods and parameters;
  some entries are out of date, please refer to the online API documentation instead.

The repository also includes small datasets in [`toydata/`](toydata/) and
example workflows in [`examples/`](examples/).

## Citation

If you use bayesDREAM in your research, please cite:

> [Citation to be added]

## Contributing and license

Issues and pull requests are welcome. bayesDREAM is released under the
[MIT License](LICENSE).
