# Results

This folder contains aggregate results from the completed ProfNER classification workflow.

- `key_metrics.csv` — dataset sizes, main validation metrics and model configuration.
- `classification_report.csv` — per-class validation precision, recall and F1.
- `confusion_matrix.csv` — validation confusion matrix.
- `test_prediction_summary.csv` — aggregate counts of predicted test labels.

The repository intentionally excludes row-level test predictions.

The test split does not provide usable ground-truth labels, so no test F1-score is claimed.
