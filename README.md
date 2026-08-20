# ProfNER — Spanish Tweet Profession Classification

### Transformer-based NLP classification with RoBERTuito and Hugging Face

This project classifies Spanish-language tweets according to whether they contain at least one mention of a profession.

It uses the **ProfNER classification dataset**, built from social-media content published during the COVID-19 pandemic, and fine-tunes **RoBERTuito**, a RoBERTa-based model pretrained specifically on Spanish Twitter data.

---

## Project Highlights

- Binary NLP classification on Spanish social-media text
- **2,786 training tweets**
- **999 validation tweets**
- Balanced training target: 1,393 observations per class
- Duplicate-text checks before modeling
- Exploratory analysis of class balance, tweet length and vocabulary
- Fine-tuning of `pysentimiento/robertuito-base-uncased`
- Hugging Face `Trainer` workflow
- **Validation accuracy: 94.29%**
- **Validation F1-score: 88.80%**
- Positive-class recall: **94.96%**
- Explicit validation/test separation and no unsupported test-score claims

---

## Classification Problem

The target distinguishes between:

| Label | Meaning |
|---|---|
| `0` | `SIN_PROFESION` — no profession is mentioned |
| `1` | `CON_PROFESION` — at least one profession is mentioned |

The task is not simply keyword detection. Tweets contain informal language, mentions, hashtags and pandemic-related vocabulary shared by both classes, so contextual language representations are useful.

---

## Exploratory Data Analysis

The training split is perfectly balanced, while the validation split reflects a substantially different class distribution.

![Training class distribution](images/class_distribution_train.png)

![Validation class distribution](images/class_distribution_validation.png)

No duplicated tweet text was detected in either training or validation.

Tweet-length analysis was also used to support a practical maximum token length for the Transformer workflow.

![Training tweet length](images/tweet_length_train.png)

---

## Model Selection

The final model is:

`pysentimiento/robertuito-base-uncased`

RoBERTuito was selected because its pretraining domain closely matches the problem:

- Spanish language
- Twitter / social-media text
- informal vocabulary and syntax
- mentions, hashtags and platform-specific patterns

This domain match makes it a stronger methodological choice than using a generic language model without considering the characteristics of the source text.

---

## Fine-Tuning Configuration

| Parameter | Value |
|---|---:|
| Learning rate | `2e-5` |
| Batch size | `8` |
| Epochs | `4` |
| Weight decay | `0.1` |
| Maximum sequence length | `128` |
| Evaluation frequency | every `50` steps |
| Model-selection metric | F1-score |
| Seed | `52` |

The best checkpoint is selected using validation F1 rather than test information.

---

## Validation Results

| Metric | Result |
|---|---:|
| Accuracy | **0.9429** |
| F1 — profession class | **0.8880** |
| Precision — profession class | **0.8339** |
| Recall — profession class | **0.9496** |

For the positive class, the model achieves particularly high recall, meaning it misses relatively few tweets that actually mention professions.

![Validation confusion matrix](images/confusion_matrix.png)

The validation confusion matrix contains:

- **716** true negatives
- **226** true positives
- **45** false positives
- **12** false negatives

---

## Vocabulary Exploration

The EDA also compares frequent vocabulary across the two target classes.

![Profession word cloud](images/wordcloud_profession.png)

The visual exploration supports the use of contextual modeling: broad pandemic vocabulary appears throughout the corpus, while profession detection depends on more specific linguistic context.

---

## Repository Structure

```text
profner-spanish-tweet-classification/
├── data/
│   └── README.md
├── images/
│   ├── README.md
│   ├── class_distribution_train.png
│   ├── class_distribution_validation.png
│   ├── confusion_matrix.png
│   ├── tweet_length_train.png
│   ├── tweet_length_validation.png
│   ├── wordcloud_no_profession.png
│   └── wordcloud_profession.png
├── notebooks/
│   └── profner_spanish_tweet_classification.ipynb
├── results/
│   ├── README.md
│   ├── classification_report.csv
│   ├── confusion_matrix.csv
│   ├── key_metrics.csv
│   └── test_prediction_summary.csv
├── src/
│   ├── __init__.py
│   └── text_classification.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Data and Prediction Policy

The raw tweet dataset is **not redistributed** in this repository.

The notebook retrieves the dataset directly from Hugging Face.

Row-level test predictions are also excluded from the public portfolio. Only their aggregate label counts are retained.

The provided test labels are placeholders rather than usable ground truth, so the project deliberately reports **validation performance only** and does not claim a test F1-score.

---

## Reproducibility

Install the dependencies with:

```bash
pip install -r requirements.txt
```

Then open:

```text
notebooks/profner_spanish_tweet_classification.ipynb
```

The notebook downloads the ProfNER dataset and RoBERTuito model automatically.

A GPU-enabled environment such as Google Colab is recommended for fine-tuning.

---

## Technology Stack

- Python
- pandas
- NumPy
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- RoBERTuito
- scikit-learn
- NLTK
- Matplotlib
- WordCloud
- Jupyter / Google Colab
- Git / GitHub

---

## Limitations

- Validation performance is based on one predefined split rather than repeated cross-validation.
- Social-media language and profession vocabulary can evolve over time.
- The model is specialized for Spanish Twitter-style text and may not generalize directly to formal documents or other domains.
- Accuracy is influenced by the imbalanced validation set, so positive-class F1 is reported separately.
- The test split does not contain usable ground truth for independent test evaluation.

---

## Possible Extensions

- Compare RoBERTuito with a general Spanish Transformer and multilingual baselines.
- Evaluate probability thresholds when false positives and false negatives have different business costs.
- Add systematic hyperparameter tuning using training/validation data only.
- Extend the problem from tweet-level classification to profession entity extraction.

---

## Author

**Anastasia García Reziapova**

Natural Language Processing Project  
Data Science, Big Data & Business Analytics
