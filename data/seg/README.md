# SEG 2016 facies contest data

Canonical source: **[seg/2016-ml-contest](https://github.com/seg/2016-ml-contest/tree/master)** (Kansas University / SEG TLE machine learning contest, October 2016).

The contest data is not openly licensed: the contest repo asks users to treat it as proprietary, for contest use only. This repo does not redistribute it. The first run of training, prediction or the tests downloads the official CSVs into `data/seg/` (git-ignored); `facies-fetch-data` does the same on demand. `facies_labels.csv` is the only bundled file.

## Official files we use

| Local file | [Official file](https://github.com/seg/2016-ml-contest/tree/master) | Role |
|------------|----------------------------------------------------------------------|------|
| `training_data.csv` | [training_data.csv](https://github.com/seg/2016-ml-contest/blob/master/training_data.csv) | 8 labeled wells, 3,232 rows |
| `validation_nofacies.csv` | [validation_data_nofacies.csv](https://github.com/seg/2016-ml-contest/blob/master/validation_data_nofacies.csv) | Blind wells **STUART** & **CRAWFORD** (no `Facies` column) |
| `facies_labels.csv` | *(bundled)* | Facies 1–9 short names (SS … BS); not the misnamed `facies_vectors.csv` on GitHub |
| `blind_stuart_crawford_core_facies.csv` | [blind_stuart_crawford_core_facies.csv](https://github.com/seg/2016-ml-contest/blob/master/blind_stuart_crawford_core_facies.csv) | Optional core labels for scoring predictions |

Predictions are written to `outputs/predictions/validation_predictions.csv` (not under `data/`).

`nofacies_data.csv` in the official repo is the same blind-well logs as `validation_data_nofacies.csv`.

## Features (contest columns)

`Facies`, `Formation`, `Well Name`, `Depth`, `GR`, `ILD_log10`, `DeltaPHI`, `PHIND`, `PE`, `NM_M`, `RELPOS`

## Your vault

Torch7 `.t7` files under `ML-SEG-contest-facies-classification-master/gram/dat/` match the same contest; this pipeline uses CSV from GitHub (or CSV you export into `config.yaml` → `data.seg.vault_root`).
