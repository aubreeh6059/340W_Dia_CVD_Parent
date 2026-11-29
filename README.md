
# Cardiovascular Disease Classification Using NHANES

## DS 340W Midterm Project

**Team Members:** Riya Merchant and Aubree Huntley

This project examines cardiovascular disease classification using data from the National Health and Nutrition Examination Survey (NHANES). Our work builds on the methodology of our parent paper and focuses on how class-balancing and feature-selection methods affect model performance.

## Research Question

How do class-balancing methods and feature-selection techniques affect CVD classification performance, and does their effectiveness vary across age groups?

## Proposed Methodology

We compare different class-balancing approaches, including no resampling, ROSE, SMOTE, and random oversampling. For feature selection, we consider no feature selection, RFE, and ANOVA.

The models considered include Logistic Regression, Random Forest, SVM, XGBoost, and LightGBM. Performance is evaluated using F1-score, recall, AUROC, and accuracy. We also plan to compare performance across age groups and use SHAP for model interpretation.

## Preprocessing comparison

These instructions reproduce the preprocessing/model comparison and figures made by `08_preprocessing_comparison.R` and `09_make_results_figures.R`.

### 1. Get the project files

Clone or download the repository from [GitHub](https://github.com/aubreeh6059/340W_Dia_CVD_Parent). Keep the folder structure intact. The repository root is the folder containing `data_clean.csv`, `08_preprocessing_comparison.R`, and `09_make_results_figures.R`.

### 2. Install the software and R packages

Install R and, optionally, RStudio. In the R console, install the packages used by the two scripts:

```r
install.packages(c(
  "caret", "ROSE", "smotefamily", "randomForest", "e1071",
  "xgboost", "lightgbm", "pROC", "ggplot2", "dplyr", "tidyr", "iml"
))
```

If installation of `lightgbm` fails on your operating system, follow the installation instructions for the R `lightgbm` package and then rerun the package installation/check. The scripts stop and name any required packages that are unavailable.

### 3. Set the working directory to the repository root

In RStudio, open the project folder, or use **Session → Set Working Directory → Choose Directory…** and select the repository root. Alternatively, replace the example path below with the location where you downloaded the repository:

```r
setwd("C:/path/to/340W_Dia_CVD_Parent")
getwd()
file.exists("data_clean.csv")
```

`file.exists("data_clean.csv")` should return `TRUE`. The working directory must be the repository root so input data, saved tables, the SHAP model bundle, and figures are read and written in the expected locations.

### 4. Run file 08 first

Run this from the repository root in RStudio:

```r
source("08_preprocessing_comparison.R")
```

Or from a terminal opened in the repository root:

```text
Rscript 08_preprocessing_comparison.R
```

File 08 evaluates 60 combinations: four resampling methods (None, ROSE, SMOTE, random oversampling), three feature-selection choices (all features, RFE, ANOVA), and five classifiers. It creates a stratified 60/20/20 training/validation/test split. Feature selection and resampling are fit on training data. CVD (`y = 1`) is the positive class; threshold-based metrics use a probability cutoff of 0.50. Combinations are ranked by validation F1, with AUROC used only to break exact F1 ties. Test metrics are calculated and saved for reporting, but should not be used to choose the winner.

RFE uses repeated five-fold cross-validation with five repeats and up to 30 features. It runs before the 60 model combinations and may take a long time. The script also fits boosting models with an inner training/validation split for early stopping. Let the script finish before running file 09; file 09 depends on the CSV outputs and saved SHAP bundle created by file 08.

File 08 writes these outputs:

- `output/tables/preprocessing_comparison_validation.csv` — validation metrics and validation rank for all 60 combinations.
- `output/tables/preprocessing_comparison_test.csv` — held-out test metrics for all combinations, carrying the validation rank for reference.
- `output/tables/preprocessing_comparison_validation_predictions.csv` — validation labels and predicted probabilities used for precision–recall curves.
- `output/tables/preprocessing_selected_features.csv` — the variables used by each feature-selection option.
- `output/tables/preprocessing_comparison_test_by_age.csv` — test metrics by age group, when age data are available.
- `output/models/preprocessing_best_model_for_shap.rds` — the validation-selected fitted model, training background data, and held-out test predictors for SHAP.

The metrics include accuracy, precision, recall, specificity, F1, AUROC, and confusion-matrix counts (TP, TN, FP, FN). Resampling and model seeds are set in the script; results can still vary across R and package versions.

### 5. Run file 09 to create the figures

After file 08 completes, run file 09 from the same repository root:

```r
source("09_make_results_figures.R")
```

File 09 saves PNG and PDF versions under `figures/results/`. It creates validation comparison heatmaps for F1, AUROC, and recall; a top-10 validation F1 ranking; precision–recall curves from validation predictions; the change in validation F1 relative to no resampling; a held-out test scorecard for the validation-selected combination; an age-group view of that combination when age results are available; and a SHAP summary for the selected model. Existing files with the same names are overwritten when the graphics save successfully.

The heatmaps and ranking compare combinations using validation results. The test scorecard reports the validation-selected combination on held-out data. The age and SHAP figures are descriptive analyses of that selected model; they do not establish statistical significance or causal effects.

### Model settings

Classifier settings follow the parent-paper replication: logistic regression uses a binomial GLM; random forest uses 500 trees and `mtry = 5`; SVM uses an RBF kernel, cost 1, and gamma 1/30; XGBoost uses depth 8, eta 0.1, 0.8 row and column subsampling, minimum child weight 1, and up to 1,000 rounds with 50-round early stopping; LightGBM uses learning rate 0.01, 31 leaves, and up to 1,000 rounds with 50-round early stopping. Boosting early stopping uses a separate 15% inner holdout from the training partition, then refits on the full outer training partition at the selected number of rounds. No hyperparameter grid search is run.

## Repository files and generated outputs

### Source files

- `00_setup.R` — package checks, options, and helper paths for the original workflow.
- `01_load_merge_nhanes.R` — reads, harmonizes, and merges NHANES XPT files.
- `02_missingness_outcome_impute.R` — handles missingness, creates outcome `y`, imputes data, and saves a cleaned dataset in the original workflow.
- `03_split_rfe_balance.R` — creates the train/test split, selects features with RFE, and balances the training data with ROSE in the original workflow.
- `04_train_models.R` — trains and evaluates five classifiers in the original workflow.
- `05_explainability.R` — produces SHAP and LIME model explanations in the original workflow.
- `06_parent_paper_baseline.R` — fits the initial parent-paper-style baseline models.
- `07_parent_paper_replication.R` — runs the updated parent-paper replication.
- `08_preprocessing_comparison.R` — evaluates all 60 model, feature-selection, and resampling combinations.
- `09_make_results_figures.R` — creates the comparison, held-out test, age-group, and SHAP figures from file 08 outputs.
- `CODE_WALKTHROUGH.md` — additional guide to the project code.

### Input data

- `data_clean.csv` — cleaned dataset used by files 08 and 09. The original NHANES XPT source files are not included.

### Tables

The `output/tables/` folder contains the following committed parent-paper replication tables:

- `baseline_comparison.csv` — initial baseline model results.
- `parent_paper_replication.csv` — updated parent-paper replication results.
- `replication_selected_features.csv` — predictors selected for the replication.
- `.gitkeep` — keeps the tables folder in Git when it has no other tracked files.

After running file 08, it generates the following additional tables in `output/tables/`:

- `preprocessing_comparison_validation.csv` — validation metrics and ranking for all 60 combinations.
- `preprocessing_comparison_test.csv` — held-out test metrics for all combinations, ordered by validation rank. Use validation results to choose a combination; do not select based on these test scores.
- `preprocessing_comparison_validation_predictions.csv` — validation labels and predicted probabilities used to create precision–recall curves.
- `preprocessing_selected_features.csv` — selected predictors for the all-features, RFE, and ANOVA feature sets.
- `preprocessing_comparison_test_by_age.csv` — test metrics by age group, when age data are available.

File 08 also saves `preprocessing_best_model_for_shap.rds` under `output/models/`. This bundle contains the validation-selected fitted model, its training background data, and held-out test predictors for the SHAP figure.

### Figures

After running file 09, figures are saved as both PNG and PDF files under `figures/results/`:

- `combination_comparison_f1` — validation F1 across the model and preprocessing combinations.
- `combination_comparison_auroc` — validation AUROC across combinations.
- `combination_comparison_recall` — validation recall across combinations.
- `top10_validation_ranked_f1` — combinations ordered by validation F1, with AUROC used to break exact F1 ties.
- `validation_pr_curves_top5` — precision–recall curves from validation predictions.
- `validation_f1_change_vs_none` — validation F1 change for each resampling method compared with no resampling.
- `selected_model_test_scorecard` — held-out test metrics for the combination selected using validation results.
- `test_age_group_metrics_selected_model` — age-group test metrics for the selected combination, when age results are available.
- `test_shap_summary_best_model` — approximate SHAP summary for the validation-selected model when the SHAP bundle is available.

Each figure name above refers to two files, one `.png` and one `.pdf`. File 09 overwrites existing figures with the same names when saving succeeds.

## Current Status

This repository contains our current code and dataset for the DS 340W midterm project. The analysis is still in development and will continue to be updated as we test the proposed methods.


## Parent Paper Replication Progress

We conducted an initial replication of the parent paper using the cleaned NHANES 2017–2023 dataset (12,382 participants).

### Methods

- **Class distribution:** 87.74% without CVD and 12.26% with CVD
- **Train/test split:** 80/20, stratified by outcome
- **Feature selection:** RFE with random forests, using 30 selected predictors
- **Class balancing:** ROSE applied to the model training data
- **Models:** Logistic Regression, Random Forest, SVM, XGBoost, and LightGBM

### Initial Results

| Model | Accuracy | Recall (CVD) | AUROC |
|---|---|---|---|
| Logistic Regression | 68.61% | 77.23% | 0.8014 |
| Random Forest | 66.91% | 78.22% | 0.7905 |
| SVM | 69.05% | 74.59% | 0.7878 |
| XGBoost | 67.80% | 76.24% | 0.7875 |
| LightGBM | 66.38% | 78.55% | 0.7889 |

These are preliminary results from a parent-paper-style replication attempt. Additional work is needed to verify that the preprocessing, feature selection, and model settings match the published methodology.

### Files

- `06_parent_paper_baseline.R` — Initial baseline models
- `07_parent_paper_replication.R` — Updated five-model replication
- `output/tables/baseline_comparison.csv` — Baseline results
- `output/tables/parent_paper_replication.csv` — Updated model results
- `output/tables/replication_selected_features.csv` — Selected predictors
