# Spam Email Classification on the Enron-Spam Corpus

Reproducible experiments for the manuscript **“Spam Email Classification Using TF-IDF and Classical Machine Learning on the Enron-Spam Corpus.”** The repository provides an executable Google Colab notebook, the generated tables, and publication-ready figures.

**Authors:** Nagham Kamil Hadi and Aymen Adil

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iraqmoon/enron-spam-classification/blob/main/wjcms_colab.ipynb)

## Overview

The notebook evaluates four classical machine-learning classifiers for binary spam-email detection:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine
- Random Forest

Emails are cleaned, de-duplicated, and represented with TF-IDF word unigrams and bigrams. The evaluation includes a stratified held-out test set, five-seed repeated stratified cross-validation, hyperparameter tuning, confusion matrices, and paired McNemar tests.

## Main results

After cleaning and exact-text de-duplication, the corpus contains **30,089 messages**: 15,550 legitimate emails and 14,539 spam emails.

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 98.59 | 98.42 | 98.66 | 98.54 |
| Logistic Regression | **99.15** | 98.84 | 99.42 | **99.13** |
| Linear SVM | 99.05 | 98.94 | 99.11 | 99.02 |
| Random Forest | 96.69 | 93.96 | **99.55** | 96.68 |

The paired McNemar comparison between Logistic Regression and Linear SVM gives \(\chi^2=5.0000\) and \(p=0.2101\); their held-out predictions are therefore not statistically distinguishable at the 0.05 level.

Complete results are available in [`results/results_tables.md`](results/results_tables.md) and [`results/results.json`](results/results.json).

## Repository structure

```text
.
├── wjcms_colab.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── results/
    ├── results.json
    ├── results_tables.md
    └── figs/
        ├── fig2_class_distribution.png
        ├── fig3_performance.png
        ├── fig4_confusion_lr.png
        └── fig_cv_supplementary.png
```

## Run in Google Colab

1. Open [`wjcms_colab.ipynb`](wjcms_colab.ipynb), or use the **Open in Colab** badge above.
2. Select **Runtime → Run all**.
3. Keep `QUICK_MODE = False` to reproduce the reported results.

The notebook downloads the public Enron-Spam dataset automatically. If the download fails, it prompts you to upload `enron_spam_data.csv` or `enron_spam_data.zip` manually.

The fast held-out experiments usually finish in a few minutes. The full grid search and repeated cross-validation are compute-intensive and may require approximately 20–40 minutes in Colab. Set `QUICK_MODE = True` only for a fast smoke test; its output is approximate and should not be reported as the manuscript result.

## Run locally

Python 3.10 or later is recommended.

```bash
git clone https://github.com/iraqmoon/enron-spam-classification.git
cd enron-spam-classification
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies and start Jupyter:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter lab wjcms_colab.ipynb
```

## Reproducibility settings

- Stratified 80/20 train–test split with random seed 42
- TF-IDF fitted only on the training partition to prevent leakage
- Word unigram and bigram features
- Maximum vocabulary size: 15,000
- Five-fold stratified cross-validation across seeds 42, 1, 7, 13, and 21
- Macro-F1 used for hyperparameter selection
- Spam treated as the positive class

The saved results were produced with NumPy 2.0.2, pandas 2.2.3, and scikit-learn 1.6.1. Small timing differences are expected across hardware; reported metrics should remain reproducible with the pinned core packages.

## Data availability

The notebook obtains the public dataset from the upstream [`MWiechmann/enron_spam_data`](https://github.com/MWiechmann/enron_spam_data) repository. Dataset files are not redistributed here. Users should consult the upstream repository for provenance and applicable data-use terms.

## Citation

If you use this implementation, please cite the associated manuscript. The final bibliographic citation can be added here after publication.

## License

No open-source license is included in this repository. Until the authors add one, standard copyright restrictions apply. If public reuse and modification are intended, the authors may add a suitable license such as MIT.
