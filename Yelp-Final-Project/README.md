# Predicting Restaurant Later Ratings from Early Review Text (DATASCI 507)

This repository contains the executable Jupyter notebook workflow for **DATASCI 507**, testing whether word-proportion features from a restaurant's earlier reviews predict its later average star rating on the Yelp Open Dataset.

## Project Overview

- **Dataset:** Yelp Open Dataset (`yelp_academic_dataset_business.json` and `yelp_academic_dataset_review.json`), filtered to businesses categorized under `"Restaurants"` with at least **34** nonempty text reviews (the sample median).
- **Chronological Split (No Same-Review Circularity):** Eligible restaurants are split 70% train / 30% test (`random_state = 507`). Within each restaurant, nonempty reviews are ordered chronologically: the first **80%** form early-review binary word proportions (`max_features = 5000`, `min_df = 10`, English stop words removed, vocabulary fitted on training early reviews only), and the remaining **20%** define the target average star rating.
- **Models Evaluated:** Training-mean baseline, Ordinary Least Squares (`LinearRegression`), and 5-fold cross-validated Ridge regression (`RidgeCV`).

## Repository & Data Setup

1. Download the Yelp Open Dataset and locate `yelp_academic_dataset_business.json` and `yelp_academic_dataset_review.json`.
2. Place both `.json` files inside a `data/` directory at the repository root:

```text
project_root/
├── eda_and_data_prep.ipynb
├── modeling_and_analysis.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── data/
    ├── yelp_academic_dataset_business.json
    └── yelp_academic_dataset_review.json
```

*(Raw JSON files and large generated artifacts are excluded from Git via `.gitignore`.)*

## How to Run

Run the commands and notebooks in order from the repository root:

```bash
# 1. Install required Python packages
pip install -r requirements.txt

# 2. Run exploratory analysis, chronological splitting, and feature/target generation
jupyter nbconvert --to notebook --execute --inplace eda_and_data_prep.ipynb

# 3. Fit models, evaluate on the held-out test set, and save figures/tables
jupyter nbconvert --to notebook --execute --inplace modeling_and_analysis.ipynb
```

*(Alternatively, open `eda_and_data_prep.ipynb` and `modeling_and_analysis.ipynb` in Jupyter or VS Code and run all cells from top to bottom in that order.)*

## Reproducibility & Academic Integrity

- Key configuration constants (`MIN_NONEMPTY_REVIEWS = 34`, `EARLY_FRACTION = 0.80`, `TEST_SIZE = 0.30`, `RANDOM_SEED = 507`, `VOCAB_SAMPLE_SIZE = 100_000`, `BATCH_SIZE = 10_000`) are defined in the top configuration cell of `eda_and_data_prep.ipynb`.
- All references cited in the accompanying IEEE conference report are verified from real sources.