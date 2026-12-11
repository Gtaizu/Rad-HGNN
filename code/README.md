# Rad-HGNN

Anonymous code and data supplement for double-blind review. The package builds a
heterogeneous biomedical graph and evaluates circRNA--drug association prediction
with five-fold edge-level cross-validation.

## Model architecture

![Rad-HGNN model architecture](Rad-HGNN.jpg)

## Environment

The reference software stack uses Python 3.10 and the versions pinned in
`requirements.txt`. A CUDA-capable GPU is recommended for the full experiment,
but the code automatically falls back to CPU when CUDA is unavailable.

Create an isolated environment:

```bash
python -m venv .venv
```

Upgrade the packaging tools and install the dependencies:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

For a specific CUDA runtime, install the matching PyTorch 2.1.2 wheel before
running the final command above. For example, for CUDA 12.1:

```bash
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Confirm the installed environment with:

```bash
python -c "import sys, dgl, numpy, pandas, sklearn, torch; print('Python', sys.version); print('PyTorch', torch.__version__); print('DGL', dgl.__version__); print('NumPy', numpy.__version__); print('pandas', pandas.__version__); print('scikit-learn', sklearn.__version__); print('CUDA available', torch.cuda.is_available())"
```

## Data

All files required by `dataset.py` are included under `data/`. The prediction
target is the binary circRNA--drug association matrix in `association.txt`.
It contains 271 circRNA rows and 218 drug columns. The similarity files are:

- `gene_seq_sim.csv`: a 271 by 271 circRNA similarity matrix after removal of
  its CSV header and index;
- `drug_str_sim.csv`: a 218 by 218 drug structural-similarity matrix after
  removal of its CSV header and index.

The remaining CSV files define circRNA--miRNA, miRNA--gene, gene--drug,
circRNA--disease, miRNA--disease, drug--disease, gene--pathway,
drug--pathway, and disease--pathway relations. Source identifiers and source
database labels are retained in the CSV columns where available.

The data are used only to construct the graph; the training code does not
download or modify external data. Dataset versions, original citations, and
redistribution terms should be reported in the paper or accompanying data
provenance statement.

## Step 1: build the graph

Run the graph builder from the package root:

```bash
python dataset.py --data_dir ./data --save_path ./heterograph_with_reverse.bin
```

The command loads the tabular files, creates all forward and reverse relation
types, prints a graph summary, and writes `heterograph_with_reverse.bin`.
This generated binary is not needed in the archive because it can be rebuilt
from the included data.

## Step 2: run a short functional check

The following command exercises the complete pipeline with one training epoch:

```bash
python train.py --graphs_path ./heterograph_with_reverse.bin --n_epoch 1 --seed 42
```

This is a functional check only and does not reproduce the reported experiment.
