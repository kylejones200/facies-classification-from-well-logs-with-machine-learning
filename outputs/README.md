# Generated outputs

This directory is created by the pipeline and is not committed to git.

| Subfolder | Contents |
|-----------|----------|
| `figures/` | PNG plots (confusion matrix, QC crossplots, well logs) |
| `models/` | `facies_classifier.pkl` joblib artifact |
| `predictions/` | `validation_predictions.csv` and similar |

Regenerate everything:

```bash
uv run facies-train
uv run facies-predict
uv run facies-plot
uv run facies-well-logs
```
