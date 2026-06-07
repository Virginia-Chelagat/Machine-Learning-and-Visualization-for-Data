# Mercedes-Benz Greener Manufacturing: Vehicle Testing Time Prediction

## Project Overview

This repository contains a machine learning and visualisation project developed for the **Mercedes-Benz Greener Manufacturing** dataset. The purpose of the project is to predict vehicle test bench duration using anonymised vehicle configuration data. The prediction output is then translated into business-friendly insights and Tableau-ready files to support production planning, capacity management, and prescriptive scheduling decisions.

The final modelling pipeline uses an **Averaged XGBoost regression model** supported by one-hot encoding, zero-variance feature filtering, fold-level feature selection, and five-fold cross-validation.

## Business Problem

Mercedes-Benz vehicles can have many different configuration combinations, which may affect how long each vehicle takes to complete test bench assessment. Inaccurate estimates of testing duration can create production bottlenecks, idle capacity, scheduling delays, and inefficient resource allocation.

This project addresses the following business question:

> Can machine learning predict vehicle test bench duration accurately enough to support better manufacturing scheduling decisions?

## Repository Contents

```text
.
├── 01_model_performance_comparison.png
├── 02_public_test_r2_ranking.png
├── 03_generalisation_gap_by_model.png
├── 04_averaged_xgboost_scorecard.png
├── 05_top_predictive_feature_ranking.png
├── 06_prescriptive_scheduling_bands.png
├── 07_model_generalisation_tradeoff.png
├── cv_summary_averaged_xgboost.csv
├── downloader.py
├── feature_importance.csv
├── file.py
├── oof_predictions.csv
├── requirements.txt
├── submission.csv
├── tableau_test_predictions.csv
├── tableau_training_predictions.csv
├── test.csv
└── train.csv
```

## Dataset

The project uses the Mercedes-Benz Greener Manufacturing dataset. The training dataset contains anonymised vehicle configuration variables and a target variable, `y`, representing the vehicle test bench duration in seconds.

Key columns include:

- `ID`: unique observation identifier
- `y`: target variable representing test bench duration in seconds
- `X0` to `X8`: categorical anonymised configuration variables
- `X10` onward: binary or numerical anonymised configuration indicators

The test dataset contains the same configuration structure but does not include the target variable `y`.

## Methodology

The modelling workflow follows these main steps:

1. Load `train.csv` and `test.csv`.
2. Separate the target variable `y` from the training features.
3. Remove the `ID` column from modelling because it is an identifier, not a predictive feature.
4. Apply one-hot encoding to categorical variables.
5. Remove zero-variance features.
6. Use five-fold cross-validation.
7. Perform feature selection inside each fold using XGBoost feature importance.
8. Train two XGBoost regression models with slightly different hyperparameters.
9. Average both model predictions to reduce variance.
10. Generate out-of-fold predictions, test predictions, feature importance outputs, and Tableau-ready files.

## Final Model

The final model is an **Averaged XGBoost Regressor**. Two XGBoost models are trained independently in each fold and their predictions are averaged.

This approach was selected because averaging helps reduce prediction variance while keeping the model simpler than a full stacking ensemble.

## Model Performance

The final model produced the following cross-validation results:

| Metric | Value |
|---|---:|
| Mean Fold R² | 0.57168 |
| Standard Deviation of Fold R² | 0.07418 |
| Overall Out-of-Fold R² | 0.56669 |
| Mean Absolute Error | 5.30597 seconds |
| Root Mean Square Error | 8.34534 seconds |

The model explains approximately **56.7%** of the variation in vehicle test bench duration. The average prediction error is approximately **5.3 seconds**, making the model useful for production planning and scheduling support.

## Cross-Validation Summary

| Fold | R² | MAE | RMSE |
|---:|---:|---:|---:|
| 1 | 0.59698 | 5.26721 | 7.92028 |
| 2 | 0.44016 | 5.65971 | 10.26561 |
| 3 | 0.60493 | 5.17930 | 7.81789 |
| 4 | 0.62058 | 5.04881 | 7.50096 |
| 5 | 0.59575 | 5.37490 | 7.91946 |

## Top Predictive Features

The final model identified the following features as the most influential predictors of test bench duration:

| Rank | Feature |
|---:|---|
| 1 | X314 |
| 2 | X261 |
| 3 | X313 |
| 4 | X232 |
| 5 | X29 |
| 6 | X127 |
| 7 | X54 |
| 8 | X263 |
| 9 | X315 |
| 10 | X328 |

Because the dataset is anonymised, the engineering meaning of each feature is not publicly available. However, the importance ranking shows that a small group of configuration indicators contributes strongly to variation in test duration.

## Tableau and Visualisation Outputs

The repository includes Tableau-ready CSV files and generated visual charts.

### Tableau-ready files

- `tableau_training_predictions.csv`: contains actual test duration, predicted duration, residuals, absolute errors, and scheduling bands for the training data.
- `tableau_test_predictions.csv`: contains predicted test duration and scheduling bands for the test data.
- `feature_importance.csv`: contains model feature importance values.
- `cv_summary_averaged_xgboost.csv`: contains fold-level R², MAE, and RMSE results.
- `oof_predictions.csv`: contains out-of-fold predictions for model validation.

### Visual outputs

- `01_model_performance_comparison.png`
- `02_public_test_r2_ranking.png`
- `03_generalisation_gap_by_model.png`
- `04_averaged_xgboost_scorecard.png`
- `05_top_predictive_feature_ranking.png`
- `06_prescriptive_scheduling_bands.png`
- `07_model_generalisation_tradeoff.png`

These visualisations can be used in the final report or Tableau dashboard to explain model performance, generalisation behaviour, feature importance, and scheduling recommendations.

## Prescriptive Scheduling Bands

Predicted test duration is converted into three operational scheduling bands:

| Predicted Duration | Scheduling Band | Interpretation |
|---:|---|---|
| Under 90 seconds | Standard priority | Normal scheduling |
| 90 to 120 seconds | Standard with increased monitoring | Normal scheduling with closer planning attention |
| Above 120 seconds | Capacity planning / engineering review | Higher-duration cases requiring capacity planning or review |

These bands do not replace quality assurance. They are intended to help production teams plan test bench capacity more efficiently.

## Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

Install the required packages:

```powershell
pip install -r requirements.txt
```

If PowerShell script execution is restricted, install requirements directly using the virtual environment Python:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Requirements

The project requires the following main Python packages:

```text
pandas
numpy
scikit-learn
xgboost
```

Depending on the local setup, additional packages may be included in `requirements.txt`.

## How to Run the Project

Run the main pipeline file:

```powershell
python file.py
```

Or run it using the virtual environment Python:

```powershell
.\.venv\Scripts\python.exe file.py
```

The script expects `train.csv` and `test.csv` to be in the same folder as `file.py`.

## Generated Outputs

After running the script, the following output files are created:

```text
submission.csv
tableau_training_predictions.csv
tableau_test_predictions.csv
feature_importance.csv
cv_summary_averaged_xgboost.csv
oof_predictions.csv
```

## Submission File

The `submission.csv` file contains final predictions for the test dataset in the following format:

```text
ID,y
1,79.326135
2,94.129904
3,79.449814
4,79.013337
5,111.934086
```

This file can be used for Kaggle-style submission or as the final prediction output.

## Project Interpretation

The model is not intended to automate quality assurance decisions or reduce test rigour. Instead, it provides predictive insight that can help production managers identify vehicles likely to require shorter, medium, or longer test bench durations.

The recommended deployment is a human-supervised Tableau dashboard where model outputs are used to support scheduling, capacity planning, and engineering review decisions.

## Limitations

The project has several limitations:

- The features are anonymised, so direct engineering interpretation is limited.
- The dataset represents historical test bench behaviour and may not reflect future vehicle platforms.
- Model performance is based on cross-validation and should be monitored if deployed in a live production environment.
- The model should support, not replace, engineering judgement and mandatory quality assurance processes.

## Author

**Virginia**  
MSc Information Technology Management  
Berlin School of Business and Innovation

## License

This project is for academic and educational purposes.
