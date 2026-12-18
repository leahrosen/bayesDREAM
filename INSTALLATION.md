# Installing bayesDREAM

This guide covers installation on a laptop, workstation, or HPC cluster. It
includes separate instructions for CPU, NVIDIA GPU, and AMD GPU environments,
followed by checks and troubleshooting.

## Before you start

You need a copy of the repository, Python, and either conda or pip. The
commands below assume a Unix-like shell and that you are in the repository
root, the directory containing `setup.py`:

```bash
git clone https://github.com/leahrosen/bayesDREAM.git
cd bayesDREAM
```

If you already have a copy, navigate to it instead. On a cluster, use a
location visible from your compute nodes.

### Choose an installation route

| Your setup | Suggested route | What it provides |
|---|---|---|
| CPU only, including a laptop without a supported GPU | [Conda: CPU](#cpu-with-conda) | CPU PyTorch, Python, R preprocessing and notebook tools |
| NVIDIA GPU | [Conda: NVIDIA CUDA](#nvidia-gpu-with-conda) | CUDA-enabled PyTorch and the same additional tools |
| AMD GPU | [Conda: AMD ROCm](#amd-gpu-with-conda-and-pip) | Conda environment plus a separately installed ROCm PyTorch |
| Existing Python environment or pip preferred | [pip](#install-with-pip) | Python packages; choose the appropriate PyTorch build yourself |
| Apptainer available | [Apptainer](#apptainer) | Container recipes for CPU, NVIDIA, and AMD |

You do not need a GPU for bayesDREAM, although larger analyses can benefit
from one. GPU availability depends on compatible hardware, drivers and
PyTorch builds. On a cluster, ask your administrators which GPU software and
modules are supported.

## Install with conda

Install conda first, and make sure `conda` is available in your shell. Choose
**one** of the following sections; each creates a separate named environment.
The environment files include R, Bioconductor's `scran`, and notebook tools
in addition to Python dependencies. R is useful for workflows such as
preparing size factors, but is not needed to import the Python package.

### CPU with conda

```bash
conda env create -f environment_cpu.yml
conda activate bayesdream_cpu
python -m pip install . psutil
```

This environment requests CPU-only PyTorch. It is also the starting point for
CPU work on clusters and Apple Silicon Macs; GPU acceleration through Apple's
MPS backend is not part of this setup.

### NVIDIA GPU with conda

Before creating the environment, check your NVIDIA driver and its supported
CUDA version:

```bash
nvidia-smi
```

Look for `Driver Version` and `CUDA Version` in the output. The CUDA version
shown is the maximum supported by the driver, not necessarily the installed
CUDA toolkit or the version PyTorch will use. If the CUDA toolkit is installed,
`nvcc --version` reports its version, but `nvcc` is not required to run a
PyTorch binary. On a cluster, run these checks inside a GPU allocation and
consult your site's documentation or administrators about compatible versions.

The supplied [`environment_cuda.yml`](environment_cuda.yml) requests CUDA
12.1. If your system requires a different supported PyTorch CUDA build, edit
the `pytorch-cuda` line **before** creating the environment. For example, for example, fo CUDA 11.8:

```yaml
- pytorch::pytorch-cuda=11.8
```

Check that the chosen version is available for your platform and compatible
with your driver. You can edit a copy instead; if you do, use that copy's
filename in the `conda env create -f` command below.

```bash
conda env create -f environment_cuda.yml
conda activate bayesdream_cuda
python -m pip install . psutil
```

After installing, use the [GPU check](#check-gpu-access) to confirm which
CUDA build PyTorch uses and whether it can see the GPU.

### AMD GPU with conda and pip

The [`environment_rocm.yml`](environment_rocm.yml) file does **not** install
PyTorch or Pyro. Install a ROCm-enabled PyTorch build before installing
bayesDREAM, so pip does not choose a generic PyTorch build for you.

```bash
conda env create -f environment_rocm.yml
conda activate bayesdream_rocm
```

Choose a PyTorch ROCm wheel compatible with your GPU, host drivers, and Python
version. For example, the environment file lists the following ROCm 6.2
installation; use it **only if your system supports that build**:

```bash
python -m pip install "torch>=2.2.0,<2.16" --index-url https://download.pytorch.org/whl/rocm6.2
python -m pip install . psutil
```

The package installation brings in Pyro and `adjustText`, which are not
included in the ROCm conda file. For other ROCm versions, consult the
[PyTorch installation instructions](https://pytorch.org/get-started/locally/)
or your cluster's documentation for the appropriate wheel. PyTorch uses the
`torch.cuda` API for ROCm devices too; see [GPU checks](#check-gpu-access).

## Install with pip

This route is useful if you prefer a smaller Python environment or already
have one. It does not install R or Bioconductor.

1. Create and activate an isolated environment. For example, on Linux or
   macOS:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   On Windows, create the environment with `py -m venv .venv`, then activate
   it with `.venv\Scripts\activate` in Command Prompt or
   `.venv\Scripts\Activate.ps1` in PowerShell. *Note:* bayesDREAM is not tested on Windows!

2. If using a GPU, install the matching PyTorch build first using the
   [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
   A generic `pip install` may not select the build needed for your GPU.
   Use PyTorch 2.2 or newer but below 2.16: Pyro currently imports
   `torch.jit.script`, which PyTorch 2.16 removed.

3. From the repository root, install the package:

   ```bash
   python -m pip install . "statsmodels>=0.14" psutil
   ```

   `setup.py` installs the declared core dependencies, including PyTorch and
   Pyro if they are not already installed. The current package imports
   `statsmodels` for diagnostic plotting, but it is not declared in
   `setup.py`; the command above installs it explicitly. `psutil` enables
   memory-aware NTC posterior batching; without it, conservative defaults are
   used.

Alternatively, [`requirements.txt`](requirements.txt) includes `statsmodels`,
`psutil`, and other dependencies with its own version constraints. To use it
with Python 3.12 or later, install a suitable PyTorch build first if needed,
then run:

```bash
python -m pip install -r requirements.txt
python -m pip install .
```

## Verify the installation

Run these commands in the activated environment. On a cluster, run the GPU
check on a compute node with the appropriate GPU allocation.

### Check the Python package

```bash
python -c "import sys, torch, pyro; from bayesDREAM import bayesDREAM; print('Python:', sys.executable); print('PyTorch:', torch.__version__); print('Pyro:', pyro.__version__); print('bayesDREAM import: OK')"
python -m pip check
```

The first command checks imports; the second reports incompatible or missing
*declared* dependencies. Neither runs a full model fit.

### Check GPU access

For either NVIDIA or AMD:

```bash
python -c "import torch; print('GPU available:', torch.cuda.is_available()); print('PyTorch CUDA build:', torch.version.cuda); print('PyTorch ROCm build:', torch.version.hip); print('Device count:', torch.cuda.device_count())"
```

`GPU available: True` means PyTorch can currently see a GPU. A CPU-only
installation should report `False`. On AMD, inspect the ROCm build value
(`torch.version.hip`); `torch.cuda.is_available()` is still the correct
availability check.

By default, bayesDREAM chooses `cuda` when PyTorch reports it available and
otherwise uses `cpu`. To select explicitly, pass `device="cpu"` or
`device="cuda"` when creating the model. PyTorch also uses `cuda` as the
device name for ROCm.

### Optional: run the import tests

From the repository root, with pytest installed:

```bash
python -m pytest tests/test_imports.py
```

For development tools, run `python -m pip install -e ".[dev]"` first.
The import tests are a not a full pipeline validation; see
[`tests/README.md`](tests/README.md) for the broader test suite.

## Notebooks and R

The conda environments include JupyterLab, Python's `ipykernel`, R, and
`IRkernel`. Start JupyterLab from the activated environment:

```bash
jupyter lab
```

Select the Python kernel associated with the environment. If it is not
listed, register it from that environment, using a distinct name:

```bash
python -m ipykernel install --user --name bayesdream --display-name "Python (bayesDREAM)"
```

Only if you want to run **R** notebooks, register the R kernel:

```bash
R -e "IRkernel::installspec(user = TRUE)"
```

Use `jupyter kernelspec list` to inspect available kernels. For a pip-only
environment, install notebook tools separately with
`python -m pip install ".[notebooks]" jupyterlab` from the repository root; R
and `IRkernel` require a separate R installation.

## Running on an HPC cluster

Create the environment on a filesystem accessible to compute nodes, following
your site's policies. You may need to load a conda or GPU module first. Use a
compute allocation for fitting and for checking GPU access; login nodes may
not expose GPUs or allow substantial computation.

For example, adapt the following SLURM script to your cluster's partition,
resource limits, module system, environment name, and workflow path:

```bash
#!/bin/bash
#SBATCH --job-name=bayesdream
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

set -e
# Load your site's conda module or initialize conda here if needed.
conda activate bayesdream_cuda
python -c "import torch; print('GPU available:', torch.cuda.is_available())"
python /path/to/your_workflow.py
```

Remove the GPU request and activate the CPU environment for a CPU job.
Resource values above are examples, not recommendations for every dataset.

## Apptainer

The repository includes CPU, CUDA, and ROCm recipes. For example, from the
repository root:

```bash
apptainer build bayesdream_cpu.sif apptainer/bayesdream_cpu.def
apptainer exec bayesdream_cpu.sif python -c "from bayesDREAM import bayesDREAM; print('Import OK')"
```

Building may require site-specific privileges or a configured remote builder.
See the [Apptainer guide](apptainer/README.md) for running workflows, binding
data directories, using `--nv` or `--rocm` on GPU hosts, and the separate
Linux aarch64 CUDA recipe for Grace Hopper nodes.

## Troubleshooting

### `conda env create` cannot solve the environment

Check that you selected an environment file for your platform and hardware,
and read the solver's conflicting package and channel messages. The files
specify multiple channels and include R as well as Python packages, so
availability can vary by platform. Consult your cluster documentation or try
the [pip route](#install-with-pip) if the conda environment is unavailable.
Do not use `environment.yml`: the repository provides the three
hardware-specific files listed above.

### `ModuleNotFoundError` or the wrong package version

Confirm that the intended environment is active and that the installation
command ran from the repository root:

```bash
python -c "import sys; print(sys.executable)"
python -m pip show bayesdream
```

Use `python -m pip` with the same `python` you use to run your workflow. In
Jupyter, check the selected kernel as well. If the missing module is
`statsmodels`, install it as described in the [pip section](#install-with-pip).

### PyTorch cannot see the GPU

First run the [GPU check](#check-gpu-access) inside an allocated GPU job.
Check the hardware, host driver, site modules, and whether the installed
PyTorch build matches CUDA or ROCm. `nvidia-smi` or your site's AMD tools may
help confirm device visibility, but do not alone prove that PyTorch can use
the GPU. If you need to replace PyTorch, follow the instructions for your
hardware and verify the build again.

### Running out of memory or fitting is slow

These are runtime resource issues rather than necessarily installation
failures. Check your job's RAM and GPU memory allocation and review fitting
and batching options.
Large datasets can require substantially more resources than the examples
in this guide.

## Next steps

Return to the [README](README.md) for a first analysis, or browse the
[documentation index](docs/README.md). For installation issues, include your
operating system, Python version, installation route, relevant error output,
and GPU/PyTorch details when opening an
[issue](https://github.com/leahrosen/bayesDREAM/issues).
