# Facies Classification from Well Logs with Machine Learning

Companion code for [`article.md`](article.md). Trains on the official **[SEG 2016 ML contest](https://github.com/seg/2016-ml-contest/tree/master)** dataset and predicts lithology on blind wells.

## Business context

Facies classification is one of the most routine tasks in petrophysics: given a set of well log curves, assign each depth interval to a lithology category. Sandstone, shale, carbonate, or something more specific to the play. Done by hand, it is slow, inconsistent between interpreters, and impossible to scale across hundreds of wells.

A classifier trained on log curves can replicate what a petrophysicist does, and generalize it across a basin.

## Project layout

```
├── config.yaml          # paths, model hyperparameters, output dirs
├── data/seg/            # SEG contest CSVs (downloaded on first run)
├── src/facies_clf/      # Python package
├── scripts/             # small maintenance utilities
├── tests/
├── outputs/             # generated (gitignored): figures, models, predictions
├── notebooks/           # legacy Jupyter exploration
└── article.md
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync --extra dev
uv run facies-fetch-data      # refresh CSVs from GitHub if needed
uv run facies-train           # train + metrics + figures
uv run facies-predict         # blind-well predictions + core score
uv run facies-well-logs       # demo log plot (SHRIMPLIN)
uv run facies-plot            # synthetic blog crossplots
```

### Outputs

| Command | Writes to |
|---------|-----------|
| `facies-train` | `outputs/models/facies_classifier.pkl`, `outputs/figures/` |
| `facies-predict` | `outputs/predictions/validation_predictions.csv`, well log PNGs |
| `facies-plot` | `outputs/figures/facies_classification.png` |
| `facies-well-logs` | `outputs/figures/well_log_overview.png` |

## Data

Official source: [seg/2016-ml-contest](https://github.com/seg/2016-ml-contest/tree/master)

| File in `data/seg/` | Role |
|---------------------|------|
| `training_data.csv` | 8 labeled wells (3,232 rows) |
| `validation_nofacies.csv` | STUART & CRAWFORD (blind) |
| `facies_labels.csv` | Facies 1–9 names |
| `blind_stuart_crawford_core_facies.csv` | Optional core truth for scoring |

Details: [`data/seg/README.md`](data/seg/README.md).

Training uses **well-based holdout** (`model.split_strategy: well_holdout`). Default held-out wells: `SHRIMPLIN`, `LUKE G U`.

## Configuration

Edit `config.yaml` at the project root. Key sections:

- `data.source` — `seg` (real) or `synthetic` (blog demo)
- `output.root` — `outputs` (all artifacts live under here)
- `model.*` — features, Random Forest settings, test wells

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check src tests
uv run ruff format src tests
```

## Notebooks

`notebooks/well_log_las_file_analysis.ipynb` is legacy. Use the `facies_clf` package and CLI commands above.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE). SEG contest data: [contest repository license](https://github.com/seg/2016-ml-contest).