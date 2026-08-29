# LA-HLH reproducible analysis code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22149221.svg)](https://doi.org/10.5281/zenodo.22149221)
[![CI](https://github.com/Yubo-Pi/la-hlh-reproducible-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Yubo-Pi/la-hlh-reproducible-analysis/actions/workflows/ci.yml)

This repository contains the complete analysis pipeline for *A Data-Driven Cytokine-Organ Injury Signature for Lymphoma-Associated Hemophagocytic Lymphohistiocytosis: A Prospective Multicenter Discovery Study*.

The pipeline regenerates the statistical analyses, 8 main figures, 6 supplementary figures, main and supplementary tables, and intermediate validation records from the separately archived source workbook.

## Data

Patient-level data are intentionally excluded from this GitHub package. Obtain the data archive from Zenodo, review its access and ethics conditions, and place the workbook at `data/multicenter_cytokine_source_data.xls`. Alternatively, pass any local path explicitly with `--data`.

## Installation

```bash
conda env create -f environment.yml
conda activate lahhlh-reproduction
```

Or use pip in a Python 3.12 environment:

```bash
python -m pip install -r requirements.txt
```

For development or reproducibility review, install the package itself in editable mode together with the test dependencies:

```bash
python -m pip install -e ".[test]"
```

## Reproduce all analyses

```bash
python run_all.py \
  --data data/multicenter_cytokine_source_data.xls \
  --output outputs \
  --mode full
```

`full` uses the release bootstrap settings. `quick` reduces bootstrap repetitions for smoke testing but retains the 10×5 nested cross-validation structure.

## Tests

```bash
python -m pytest -q
```

## Repository contents

- `lahhlh_repro/`: analysis, modeling, validation, and figure modules.
- `run_all.py`: one-command pipeline entry point.
- `tests/`: regression tests.
- `docs/`: computational methods, complete reproduction instructions, and data-governance notes.

## Research-use warning

The locked equation, probabilities, and thresholds are for independent research verification only. They are not externally validated clinical tools and must not be used for patient care.

## Citation and license

Use `CITATION.cff` for citation (v1.0.2; DOI: 10.5281/zenodo.22163751). The code is released under the MIT License (see `LICENSE`).

For step-by-step reproduction instructions, start with [`docs/CODE_REPRODUCTION_GUIDE.md`](docs/CODE_REPRODUCTION_GUIDE.md).
