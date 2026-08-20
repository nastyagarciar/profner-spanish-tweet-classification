# Data

The source dataset is **not copied into this repository**.

The notebook downloads the public ProfNER classification dataset directly from the Hugging Face Hub:

`luisgasco/profner_classification_master`

The dataset contains:

- `train` — tweet ID, text and binary label
- `validation` — tweet ID, text and binary label
- `test` — tweet ID and text; the provided label field is a placeholder and is not used as ground truth

The target is:

- `0` — `SIN_PROFESION`
- `1` — `CON_PROFESION`

No raw tweet files are redistributed in this portfolio repository.
