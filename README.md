# MEHP-T2DM machine-learning analysis

This repository contains the code and input data for the exploratory machine-learning prioritization described in the MEHP study.

## Input data

- `data/raw/PPI_Top20.csv` contains the 20 candidate genes retained from the PPI network analysis.
- `data/processed/data_train.csv` contains the processed GSE18732 training matrix, with 47 controls and 45 T2DM samples after exclusion of glucose-intolerant samples.
- `data/processed/data_valid.csv` contains the processed GSE29221 selection-cohort matrix, with 12 control and 12 T2DM arrays from three donors per class and technical replicates.

The GEO SOFT files are not included. The optional preprocessing step downloads them from GEO using GEOparse.

## Run the analysis

Install the pinned dependencies from `requirements.txt`, then run:

```bash
python run_analysis.py
```

To download and preprocess the GEO datasets before running the analysis, use:

```bash
python run_analysis.py --preprocess
```

The scripts generate figures, tables, and a fitted model in `results/` and `models/`. These generated files are excluded from this repository.

## Interpretation

GSE29221 was used to rank the benchmark pipelines. Its AUC is an exploratory selection-cohort result, not an independent validation estimate. The cohort contains technical replicates from only three donors per class, so the arrays should not be interpreted as independent biological samples.
