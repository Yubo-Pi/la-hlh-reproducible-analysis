# Reproduction Guide

## 1. Purpose and scope

This guide describes how to reproduce the computational results for:

> *A Data-Driven Cytokine-Organ Injury Signature for Lymphoma-Associated Hemophagocytic Lymphohistiocytosis: A Prospective Multicenter Discovery Study*

The repository rebuilds the statistical analyses, 8 main figures, 6 supplementary figures, main and supplementary tables, and model-validation records from the separately archived source workbook.

## 2. Repository layout

```text
.
├── run_all.py                  # Command-line entry point
├── lahhlh_repro/               # Analysis and visualization modules
├── tests/                      # Regression tests
├── docs/                       # Methods, reproduction guide, and data-access notes
├── requirements.txt            # Supported dependency ranges
├── environment.yml             # Conda environment specification
└── CITATION.cff                # Citation metadata
```

Patient-level data, fitted model binaries, manuscript files, and patient-level generated outputs must not be committed to the public GitHub repository.

## 3. System requirements

- Python 3.12 is recommended.
- Tested release environment:
  - Python 3.12.4
  - NumPy 1.26.4
  - pandas 2.2.2
  - SciPy 1.12.0
  - scikit-learn 1.8.0
- A multicore CPU is helpful but not required.
- The full run may take several minutes to tens of minutes, depending on hardware.
- No GPU is required.

Each run records its Python and scientific-library versions in `outputs/environment_used.json`. Exact numerical agreement is most likely when the documented dependency versions are used.

## 4. Obtain and verify the data

The source workbook is distributed separately through the associated Zenodo data record because it contains sensitive clinical research data.

After obtaining authorized access, place the workbook at:

```text
data/multicenter_cytokine_source_data.xls
```

or retain it elsewhere and pass its absolute path with `--data`.

Verify the downloaded data archive before use:

```bash
cd /path/to/Zenodo_Data_Package
shasum -a 256 -c CHECKSUMS.sha256
```

On Linux, `sha256sum -c CHECKSUMS.sha256` may be used instead if the manifest is converted to the local command's expected format.

The loader will stop if the workbook does not contain 119 columns and 89 analyzable records with the expected 75/14 case-control split.

## 5. Create the software environment

### Option A: Conda

```bash
conda env create -f environment.yml
conda activate lahhlh-reproduction
```

### Option B: venv and pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## 6. Run the complete analysis

From the repository root:

```bash
python run_all.py \
  --data data/multicenter_cytokine_source_data.xls \
  --output outputs \
  --mode full
```

The command executes eight stages:

1. source-workbook loading and validation;
2. descriptive, FDR, correlation, CSS, subtype, and longitudinal analyses;
3. conditional fixed-panel and elastic-net validation;
4. stability analysis and end-to-end nested feature-discovery validation;
5. locked research specification and longitudinal probabilities;
6. domain, largest-center, and center-held-out sensitivity analyses;
7. restricted-GAM and assay-boundary sensitivity analyses;
8. generation of all main and supplementary figures and the output manifest.

### Full versus quick mode

`--mode full` uses the release settings, including 10,000 bootstrap repetitions where specified, 500 stability subsamples, and 200 partial-effect curve bootstraps.

For a faster smoke test:

```bash
python run_all.py \
  --data data/multicenter_cytokine_source_data.xls \
  --output outputs_quick \
  --mode quick
```

Quick mode reduces bootstrap counts only. It retains the manuscript's 10 repetitions × 5 outer folds and the nested tuning structure. Quick-mode bootstrap confidence limits are not the release results.

## 7. Output structure

```text
outputs/
├── tables/          # Main Tables 1–6 and Supplementary Tables S1–S14
├── figures/         # Main Figures 1–8 and Supplementary Figures S1–S6, PNG and PDF
├── intermediate/    # Per-repeat, per-fold, tuning, prediction, and sensitivity records
├── models/          # Locked research model and metadata
├── environment_used.json
└── MANIFEST.csv     # Size and SHA-256 of every generated output
```

Important review files include:

- `outputs/tables/Table_S4_locked_research_specification.csv`
- `outputs/intermediate/core6_full_outer_predictions.csv`
- `outputs/intermediate/core6_full_tuning.csv`
- `outputs/intermediate/end_to_end_outer_predictions.csv`
- `outputs/intermediate/end_to_end_tuning.csv`

## 8. Verify the run

### Regression tests

Set the data path and run the tests:

```bash
export LAHLH_DATA=/absolute/path/to/multicenter_cytokine_source_data.xls
python -m pytest -q
```

Expected result in the tested environment:

```text
5 passed
```

If `LAHLH_DATA` is not set and the workbook is not present in `data/`, the data-dependent tests are skipped.

## 9. Reproducibility controls

- Cross-validation, bootstrap, subsampling, and plotting random-number generators use explicit seeds.
- Imputation and scaling are fitted only within training data.
- Hyperparameter tuning and probability recalibration are confined to training folds.
- End-to-end validation repeats feature ranking and panel selection inside each outer-training fold.
- The output directory records the actual Python and scientific-library versions.

See `docs/METHODS.md` for the encoded analysis rules.

## 10. Common problems

### `FileNotFoundError` for the workbook

Confirm that the data archive has been downloaded and either place the workbook in `data/` or provide `--data /absolute/path/file.xls`.

### `ImportError: xlrd`

Install the complete dependency set:

```bash
python -m pip install -r requirements.txt
```

### Small numerical differences across systems

Use the tested Python and library versions. Optimization and boundary P values may differ in the last displayed digit across BLAS implementations or scikit-learn versions.

### Font warnings

Font-cache warnings do not change numerical results. Figure geometry may vary slightly if the required fonts are unavailable.

### Tests are skipped

Set `LAHLH_DATA` or place the workbook in `data/`. The source data are deliberately excluded from GitHub.

## 11. Responsible use

The locked equation, predicted probabilities, and thresholds are provided for independent research verification. They have not undergone independent center-diverse external validation and must not be used for clinical decision-making or patient care.

Do not commit patient-level source data, intermediate predictions, or fitted model files to a public repository. Follow the access conditions in the associated data record and do not attempt participant re-identification.

## 12. Citation and archival release

Citation metadata are provided in `CITATION.cff`. Before creating the final GitHub release:

1. bump the version in `CITATION.cff`, `.zenodo.json`, and `lahhlh_repro/__init__.py`, and record the new Zenodo DOI in `CITATION.cff`;
2. confirm the MIT license file is present and matches the approved text;
3. create a versioned Git tag and GitHub release;
4. archive the tagged release on Zenodo and record the resulting DOI in `CITATION.cff`.

The manuscript, software, and dataset should be linked in Zenodo using related identifiers rather than merged into a single undifferentiated archive.
